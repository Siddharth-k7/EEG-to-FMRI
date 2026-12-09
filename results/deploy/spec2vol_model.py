"""
spec2vol_model.py - Spec2VolCAMU-Net model definition, pulled out of
02_Train_Spec2VolCAMU_Net.ipynb so it can be imported at deployment time.

Project : EEG -> fMRI volume synthesis
Author  : Siddharth Kancharla (S20240030402)
Guide   : Rafi Sir

The module / parameter names match the reference implementation of the paper
(He et al., 2025, arXiv:2505.09521), so best_model.pth loads into either one.

Only needs: torch. No mamba_ssm install required - selective_scan_torch is a
pure-PyTorch selective scan. If mamba_ssm happens to be installed on the
deployment machine and CUDA is available, pass scan_backend="mamba_ssm" for speed.

    from spec2vol_model import Spectrogram2fMRI
    model = Spectrogram2fMRI()
    model.load_state_dict(torch.load("best_model.pth", map_location="cpu"))

Input  : (N, 20, 64, 249) float32 in 0-1
Output : (N, 30, 64, 64)  float32, unbounded (no sigmoid)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

# ---------------------------------------------------------------------------------
# The "selective scan" - the heart of a Mamba block.
#
# Picture a short list of tokens (here: the cells of a small feature map, read in order).
# The scan walks along the list once, carrying a small memory "x" with it:
#
#     x  =  (how much to keep) * x  +  (how much to write) * current_token
#     y  =  read-out of x
#
# "Selective" means the keep / write / read amounts are computed from the tokens themselves.
#
# The original repo calls a hand-written CUDA version of this loop (package: mamba_ssm).
# That package must be compiled against your exact CUDA install and often fails, especially
# on Windows. The function below is the same arithmetic in ordinary PyTorch. Our token lists
# are short (256 at most), so the plain loop is fast enough - and it runs anywhere.
# ---------------------------------------------------------------------------------

def selective_scan_torch(u, delta, A, B, C, D, delta_bias):
    """Pure-PyTorch selective scan. Same maths as mamba_ssm's selective_scan_fn.

    u, delta   : (batch, K*d, L)   tokens and their step sizes, for K scan directions
    A          : (K*d, N)          how fast each memory slot forgets
    B, C       : (batch, K, N, L)  write / read weights, one set per direction
    D          : (K*d,)            a direct shortcut from input to output
    delta_bias : (K*d,)
    returns    : (batch, K*d, L)
    """
    b, KD, L = u.shape
    K, N = B.shape[1], A.shape[1]
    d = KD // K

    delta = F.softplus(delta + delta_bias[None, :, None])                  # step sizes, always positive
    keep = torch.exp(delta.unsqueeze(2) * A[None, :, :, None])             # (b, KD, N, L)  "how much to keep"
    write = ((delta * u).view(b, K, d, 1, L) * B.view(b, K, 1, N, L)).view(b, KD, N, L)   # "what to write"
    read = C.view(b, K, 1, N, L)                                           # "how to read out"

    x = u.new_zeros(b, KD, N)                                              # the memory starts empty
    ys = []
    for i in range(L):                                                     # walk along the token list
        x = keep[..., i] * x + write[..., i]
        ys.append((x.view(b, K, d, N) * read[..., i]).sum(-1).view(b, KD))
    y = torch.stack(ys, dim=2)                                             # (b, KD, L)
    return y + u * D[None, :, None]


# Use the compiled CUDA kernel if it happens to be installed, otherwise the function above.
# Both give the same numbers, and weights trained with one load fine with the other.
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _mamba_scan
    HAVE_MAMBA_SSM = True
except Exception:
    _mamba_scan, HAVE_MAMBA_SSM = None, False


def selective_scan(u, delta, A, B, C, D, delta_bias, backend):
    if backend == "mamba_ssm":
        return _mamba_scan(u, delta, A, B, C, D, z=None, delta_bias=delta_bias,
                           delta_softplus=True, return_last_state=False)
    return selective_scan_torch(u, delta, A, B, C, D, delta_bias)

# ---------------------------------------------------------------------------------
# The decoder: a Vision-Mamba U-Net (VM-UNet).
#
# A U-Net squeezes a picture down in steps (to see the big picture), then grows it back
# in steps (to redraw the detail), passing "skip" copies across so detail is not lost.
# Here every step is built from Mamba blocks instead of convolutions.
#
# Module and parameter names are kept identical to the repo (vmunet/vmamba.py), so a
# checkpoint trained here loads into the repo's code and the other way round.
# ---------------------------------------------------------------------------------

class DropPath(nn.Module):
    """During training, randomly skip a whole block for some samples (regularisation)."""
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class PatchEmbed2D(nn.Module):
    """Cut the 64x64 map into 4x4 patches -> a 16x16 grid of tokens."""
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        return self.norm(self.proj(x).permute(0, 2, 3, 1))          # (B, H/4, W/4, C)


class PatchMerging2D(nn.Module):
    """Going down: halve the grid size, double the channels."""
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


def _pixel_expand(x, scale):
    """(B, H, W, scale*scale*c) -> (B, H*scale, W*scale, c): spread channels out into space."""
    B, H, W, C = x.shape
    c = C // (scale * scale)
    x = x.view(B, H, W, scale, scale, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H * scale, W * scale, c)


class PatchExpand2D(nn.Module):
    """Going up: double the grid size, halve the channels."""
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim * 2
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        return self.norm(_pixel_expand(self.expand(x), self.dim_scale))


class Final_PatchExpand2D(nn.Module):
    """The last step up: 16x16 tokens -> 64x64 pixels."""
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        return self.norm(_pixel_expand(self.expand(x), self.dim_scale))


class SS2D(nn.Module):
    """2D selective scan: read the token grid in 4 directions (rows forward and backward,
    columns forward and backward), run the scan on each, and add the four results."""
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_min=0.001, dt_max=0.1,
                 dt_init_floor=1e-4, scan_backend="torch"):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.scan_backend = scan_backend
        K = 4                                                         # four scan directions

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=(d_conv - 1) // 2,
                                groups=self.d_inner, bias=True)
        self.act = nn.SiLU()

        # one projection per direction, stored stacked: (K, dt_rank + 2*d_state, d_inner)
        self.x_proj_weight = nn.Parameter(torch.stack(
            [nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False).weight for _ in range(K)], dim=0))

        # step-size projections, initialised so that softplus(bias) lies between dt_min and dt_max
        dt_w, dt_b = [], []
        for _ in range(K):
            lin = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            nn.init.uniform_(lin.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
            dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            dt = dt.clamp(min=dt_init_floor)
            with torch.no_grad():
                lin.bias.copy_(dt + torch.log(-torch.expm1(-dt)))    # inverse of softplus
            dt_w.append(lin.weight); dt_b.append(lin.bias)
        self.dt_projs_weight = nn.Parameter(torch.stack(dt_w, dim=0))   # (K, d_inner, dt_rank)
        self.dt_projs_bias = nn.Parameter(torch.stack(dt_b, dim=0))     # (K, d_inner)

        # forgetting rates: memory slot n forgets at rate n  (stored as a logarithm)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(K * self.d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A))                        # (K*d_inner, d_state)
        self.Ds = nn.Parameter(torch.ones(K * self.d_inner))            # (K*d_inner,)

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward_core(self, x):
        B, _, H, W = x.shape
        L, K = H * W, 4

        # the four reading orders: row-wise, column-wise, and both reversed
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, 2, 3).contiguous().view(B, -1, L)], dim=1)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)             # (B, 4, d, L)

        x_dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)

        out_y = selective_scan(
            xs.float().reshape(B, -1, L), dts.contiguous().float().view(B, -1, L),
            -torch.exp(self.A_logs.float()), Bs.float(), Cs.float(), self.Ds.float(),
            self.dt_projs_bias.float().view(-1), backend=self.scan_backend,
        ).view(B, K, -1, L)

        # undo the four reading orders so everything lines up again
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), 2, 3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), 2, 3).contiguous().view(B, -1, L)
        return out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y

    def forward(self, x):
        B, H, W, _ = x.shape
        x, z = self.in_proj(x).chunk(2, dim=-1)
        x = self.act(self.conv2d(x.permute(0, 3, 1, 2).contiguous()))
        y = self.forward_core(x)
        y = torch.transpose(y, 1, 2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y) * F.silu(z)
        return self.out_proj(y)


class VSSBlock(nn.Module):
    """One Mamba block: normalise -> 2D selective scan -> add back to the input."""
    def __init__(self, hidden_dim, drop_path=0.0, norm_layer=nn.LayerNorm, d_state=16, scan_backend="torch"):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state, scan_backend=scan_backend)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return x + self.drop_path(self.self_attention(self.ln_1(x)))


class _VSSStage(nn.Module):
    """A stack of Mamba blocks. `grad_checkpoint` trades a little speed for a lot less GPU memory:
    the block's intermediate results are thrown away and recomputed when gradients are needed.
    The gradients themselves are unchanged."""
    def _run_blocks(self, x):
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x


class VSSLayer(_VSSStage):
    """Encoder stage: blocks, then shrink."""
    def __init__(self, dim, depth, drop_path, norm_layer=nn.LayerNorm, downsample=None, d_state=16,
                 scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.blocks = nn.ModuleList([VSSBlock(dim, drop_path[i], norm_layer, d_state, scan_backend) for i in range(depth)])
        self.downsample = downsample(dim=dim, norm_layer=norm_layer) if downsample is not None else None

    def forward(self, x):
        x = self._run_blocks(x)
        return self.downsample(x) if self.downsample is not None else x


class VSSLayer_up(_VSSStage):
    """Decoder stage: grow, then blocks."""
    def __init__(self, dim, depth, drop_path, norm_layer=nn.LayerNorm, upsample=None, d_state=16,
                 scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.blocks = nn.ModuleList([VSSBlock(dim, drop_path[i], norm_layer, d_state, scan_backend) for i in range(depth)])
        self.upsample = upsample(dim=dim, norm_layer=norm_layer) if upsample is not None else None

    def forward(self, x):
        if self.upsample is not None:
            x = self.upsample(x)
        return self._run_blocks(x)


class VSSM(nn.Module):
    """The full U-shaped network of Mamba stages."""
    def __init__(self, in_chans=3, num_classes=1, depths=(2, 2, 9, 2), depths_decoder=(2, 9, 2, 2),
                 dims=(96, 192, 384, 768), dims_decoder=(768, 384, 192, 96), d_state=16, drop_path_rate=0.2,
                 scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        n = len(depths)
        self.patch_embed = PatchEmbed2D(patch_size=4, in_chans=in_chans, embed_dim=dims[0])
        self.pos_drop = nn.Dropout(p=0.0)

        # blocks deeper in the network are skipped more often during training
        dpr = [v.item() for v in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_dec = [v.item() for v in torch.linspace(0, drop_path_rate, sum(depths_decoder))][::-1]

        self.layers = nn.ModuleList([
            VSSLayer(dims[i], depths[i], dpr[sum(depths[:i]):sum(depths[:i + 1])],
                     downsample=PatchMerging2D if i < n - 1 else None, d_state=d_state,
                     scan_backend=scan_backend, grad_checkpoint=grad_checkpoint) for i in range(n)])

        self.layers_up = nn.ModuleList([
            VSSLayer_up(dims_decoder[i], depths_decoder[i], dpr_dec[sum(depths_decoder[:i]):sum(depths_decoder[:i + 1])],
                        upsample=PatchExpand2D if i != 0 else None, d_state=d_state,
                        scan_backend=scan_backend, grad_checkpoint=grad_checkpoint) for i in range(n)])

        self.final_up = Final_PatchExpand2D(dim=dims_decoder[-1], dim_scale=4)
        self.final_conv = nn.Conv2d(dims_decoder[-1] // 4, num_classes, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.pos_drop(self.patch_embed(x))
        skips = []
        for layer in self.layers:                    # down the U, remembering each level
            skips.append(x)
            x = layer(x)
        for i, layer_up in enumerate(self.layers_up):   # back up the U, adding the remembered levels
            x = layer_up(x) if i == 0 else layer_up(x + skips[-i])
        x = self.final_up(x).permute(0, 3, 1, 2)
        return self.final_conv(x)


class VMUNet(nn.Module):
    def __init__(self, input_channels=3, num_classes=1, scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        self.vmunet = VSSM(in_chans=input_channels, num_classes=num_classes,
                           scan_backend=scan_backend, grad_checkpoint=grad_checkpoint)

    def forward(self, x):
        return self.vmunet(x)

# ---------------------------------------------------------------------------------
# The encoder (the paper's "MD-TF-CAE") and the full model.
#
# INPUT   (batch, 20, 64, 249)   20 EEG windows   x  64 channels  x  249 frequency bins
# OUTPUT  (batch, 30, 64, 64)    30 fMRI slices   x  64  x  64 voxels
#
# The network is 2D. It treats the input like an image that is 64 tall (channels) and
# 249 wide (frequency bins), with the 20 time windows as its "colour channels". It
# treats the output like a 64x64 image with 30 colour channels (the slices).
# ---------------------------------------------------------------------------------

class MultiScaleConv(nn.Module):
    """Three small filters side by side, then mixed together:
       3x1 looks at neighbouring rows (EEG channels), 1x3 at neighbouring columns
       (frequency bins), 3x3 at both."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch1 = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=(3, 1), padding=(1, 0)), nn.SiLU())
        self.branch2 = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=(1, 3), padding=(0, 1)), nn.SiLU())
        self.branch3 = nn.Sequential(nn.Conv2d(in_channels, 32, kernel_size=(3, 3), padding=(1, 1)), nn.SiLU())
        self.fusion = nn.Sequential(nn.Conv2d(96, out_channels, kernel_size=(1, 1)), nn.SiLU())

    def forward(self, x):
        return self.fusion(torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1))


class TimeSelfAttention(nn.Module):
    """Self-attention along the last axis: every position in a row can look at every other
    position in that row. (The repo names it "time"; with our data layout the last axis is
    frequency - see the note under this cell.)"""
    def __init__(self, embed_dim, num_heads, fast=True):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.fast = fast

    def forward(self, x):
        N, C, H, W = x.shape
        x = x.permute(3, 0, 2, 1).reshape(W, N * H, C)        # one sequence of length W per row
        # need_weights=False gives the same output but skips building the big attention map
        out, _ = self.attn(x, x, x, need_weights=not self.fast)
        return out.reshape(W, N, H, C).permute(1, 3, 2, 0)


class EncoderBlock(nn.Module):
    def __init__(self, channels, num_heads, fast_attention=True):
        super().__init__()
        self.multi_scale = MultiScaleConv(channels, channels)
        self.ln1 = nn.LayerNorm(channels)
        self.attn = TimeSelfAttention(channels, num_heads, fast=fast_attention)
        self.ln2 = nn.LayerNorm(channels)
        # halve the width (249 -> 125 -> 63), leave the height alone
        self.downsample = nn.Conv2d(channels, channels, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1))

    def forward(self, x):
        x = self.multi_scale(x) + x                                        # local patterns
        x = self.ln1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.attn(x) + x                                               # long-range patterns
        x = self.ln2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return self.downsample(x)


class SpectrogramEncoder(nn.Module):
    """(N, 20, 64, 249) -> (N, 256, 64, 64)"""
    def __init__(self, in_dim=20, out_dim=256, num_heads=8, fast_attention=True):
        super().__init__()
        self.initial_conv = nn.Sequential(nn.Conv2d(in_dim, out_dim, kernel_size=(3, 3), padding=(1, 1)), nn.SiLU())
        self.block1 = EncoderBlock(out_dim, num_heads, fast_attention)
        self.block2 = EncoderBlock(out_dim, num_heads, fast_attention)

    def forward(self, x):
        x = self.initial_conv(x)          # (N, 256, 64, 249)   the 20 windows are mixed into 256 feature maps
        x = self.block1(x)                # (N, 256, 64, 125)
        x = self.block2(x)                # (N, 256, 64, 63)
        # pad with zeros up to a 64 x 64 square, the size the decoder expects
        return F.pad(x, (0, 64 - x.shape[-1], 0, 64 - x.shape[-2]), mode="constant", value=0)


class fMRIDecoder(nn.Module):
    """(N, 256, 64, 64) -> (N, 30, 64, 64)"""
    def __init__(self, in_dim=256, out_dim=30, scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        self.model = VMUNet(input_channels=in_dim, num_classes=out_dim,
                            scan_backend=scan_backend, grad_checkpoint=grad_checkpoint)

    def forward(self, x):
        return self.model(x)


class Spectrogram2fMRI(nn.Module):
    """Spec2VolCAMU-Net: EEG spectrogram stack in, fMRI volume out."""
    def __init__(self, in_dim=20, out_dim=30, hidden_dim=256, scan_backend="torch",
                 grad_checkpoint=False, fast_attention=True):
        super().__init__()
        self.encoder = SpectrogramEncoder(in_dim=in_dim, out_dim=hidden_dim, fast_attention=fast_attention)
        self.decoder = fMRIDecoder(in_dim=hidden_dim, out_dim=out_dim,
                                   scan_backend=scan_backend, grad_checkpoint=grad_checkpoint)

    def forward(self, x):
        return self.decoder(self.encoder(x))