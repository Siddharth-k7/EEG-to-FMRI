# %% ---------- cell 2 ----------
# ── RUN THIS CELL ON: CPU or GPU (detects GPU) ──

# PyTorch itself is NOT installed here - get the CUDA build from pytorch.org first.
# !pip install -q torchmetrics h5py numpy matplotlib

import json, math, time, copy, os
from pathlib import Path

import numpy as np
import h5py
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

# SSIM (structural similarity) - used both in the loss and as the main score
try:
    from torchmetrics.functional.image import structural_similarity_index_measure
except ImportError:
    from torchmetrics.functional import structural_similarity_index_measure

plt.rcParams["figure.dpi"] = 110

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch", torch.__version__)
if DEVICE.type == "cuda":
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU    : {gpu.name}, {gpu.total_memory/1024**3:.1f} GB")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    print("GPU    : NONE FOUND. This notebook will run, but real training on a CPU would take weeks.")
    print("         Check that you installed the CUDA build of PyTorch.")

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _mamba_scan
    HAVE_MAMBA_SSM = True
    print("Mamba   : CUDA kernel found (will use for decoder)")
except Exception:
    _mamba_scan, HAVE_MAMBA_SSM = None, False
    print("Mamba   : CUDA kernel not found (will use pure PyTorch fallback)")

# %% ---------- cell 3 ----------
# ── RUN THIS CELL ON: CPU ──

H5_DIR  = Path("./NODDI_h5_marker_aligned")
RUN_DIR = Path("./runs_tse_marker_aligned")

FOLDS = [["44"]]

EPOCHS       = 50
BATCH_SIZE   = 16
ACCUM_STEPS  = 2
LR           = 1e-3
WARMUP_STEPS = 50
SEED         = 42
LR_SCHEDULE = "repo"

N_TEMPORAL   = 32
N_SPATIAL    = 32
OUT_DIM      = 256

SCAN_BACKEND    = "auto"
GRAD_CHECKPOINT = "auto"

RESUME     = True
SAVE_EVERY = 10
SMOKE_TEST = False

if SMOKE_TEST:
    EPOCHS, BATCH_SIZE, ACCUM_STEPS, WARMUP_STEPS, SAVE_EVERY = 2, 2, 2, 1, 1
    RUN_DIR = Path(str(RUN_DIR) + "_smoke")
    print("SMOKE TEST enabled.\n")

# %% ---------- cell 5 ----------
# ── RUN THIS CELL ON: CPU (uses ~7 GB system RAM) ──

ALL_SUBJECTS = sorted(p.stem for p in H5_DIR.glob("*.h5"))
assert ALL_SUBJECTS, f"No .h5 files found in {H5_DIR.resolve()}."

if FOLDS == "all":
    FOLDS = [[s] for s in ALL_SUBJECTS]
for fold in FOLDS:
    assert all(s in ALL_SUBJECTS for s in fold), f"Test subject(s) {fold} not found."

with h5py.File(H5_DIR / f"{ALL_SUBJECTS[0]}.h5", "r") as f:
    n_per, eeg_shape, fmri_shape = f["eeg"].shape[0], f["eeg"].shape[1:], f["fmri"].shape[1:]

N_TOTAL = n_per * len(ALL_SUBJECTS)
ram_gb = N_TOTAL * (np.prod(eeg_shape) + np.prod(fmri_shape)) * 4 / 1024**3
print(f"Subjects : {len(ALL_SUBJECTS)}  {ALL_SUBJECTS}")
print(f"Pairs    : {N_TOTAL:,}  ({n_per} per subject)")
print(f"RAM used : about {ram_gb:.1f} GB as float32")

EEG_ALL  = torch.empty((N_TOTAL,) + tuple(eeg_shape),  dtype=torch.float32)
FMRI_ALL = torch.empty((N_TOTAL,) + tuple(fmri_shape), dtype=torch.float32)
ROWS = {}

t0 = time.time()
for k, subj in enumerate(ALL_SUBJECTS):
    a, b = k * n_per, (k + 1) * n_per
    with h5py.File(H5_DIR / f"{subj}.h5", "r") as f:
        assert f["eeg"].shape[0] == n_per
        EEG_ALL[a:b]  = torch.from_numpy(f["eeg"][:].astype(np.float32, copy=False))
        FMRI_ALL[a:b] = torch.from_numpy(f["fmri"][:].astype(np.float32, copy=False))
    ROWS[subj] = (a, b)
print(f"Loaded in {time.time()-t0:.0f} s.   EEG {tuple(EEG_ALL.shape)}   fMRI {tuple(FMRI_ALL.shape)}")

# %% ---------- cell 7 ----------
# ── RUN THIS CELL ON: CPU ──

EEG_MIN = float(EEG_ALL.min())
EEG_MAX = float(EEG_ALL.max())
print(f"Global EEG range : {EEG_MIN:.4f} to {EEG_MAX:.4f}")
print(f"fMRI range       : {float(FMRI_ALL.min()):.2f} to {float(FMRI_ALL.max()):.2f}  (already 0-1)")

info_path = H5_DIR / "dataset_info.json"
if info_path.exists():
    info = json.loads(info_path.read_text())
    same = abs(info["eeg_global_min"] - EEG_MIN) < 1e-4 and abs(info["eeg_global_max"] - EEG_MAX) < 1e-4
    print("Matches notebook 01:", "yes" if same else "NO")

def normalise_eeg(x):
    return (x - EEG_MIN) / (EEG_MAX - EEG_MIN + 1e-10)

# %% ---------- cell 9 ----------
# ── RUN THIS CELL ON: CPU (defines the class; batches move to GPU at training time) ──

class Batches:
    def __init__(self, rows, batch_size, shuffle, seed=0):
        self.rows, self.batch_size, self.shuffle = torch.as_tensor(rows), batch_size, shuffle
        self.rng = torch.Generator().manual_seed(seed)

    def __len__(self):
        return math.ceil(len(self.rows) / self.batch_size)

    def __iter__(self):
        order = self.rows[torch.randperm(len(self.rows), generator=self.rng)] if self.shuffle else self.rows
        for s in range(0, len(order), self.batch_size):
            idx = order[s : s + self.batch_size]
            eeg  = normalise_eeg(EEG_ALL[idx].to(DEVICE, non_blocking=True))
            fmri = FMRI_ALL[idx].to(DEVICE, non_blocking=True)
            yield eeg, fmri

def rows_of(subjects):
    return torch.cat([torch.arange(*ROWS[s]) for s in subjects])

# %% ---------- cell 11 ----------
# ── RUN THIS CELL ON: CPU (defines the architecture) ──

class TSEncoder(nn.Module):
    """Temporal-Spatial Encoder: (B, 20, 64, 249) -> (B, 256, 64, 64).

    The key idea: process the 20 EEG time windows FIRST with 1D-style convolutions,
    THEN process the 64-channel x 249-frequency spectrogram with 2D convolutions.
    This ensures the EEG's temporal dynamics actually influence the output.
    """
    def __init__(self, n_temporal=32, n_spatial=32, out_dim=256):
        super().__init__()

        # === 1. TEMPORAL BRANCH ===
        # Process the 20 time windows with 1D-style convolutions.
        # Kernel (3, 1) means: 3 in time, 1 in frequency -> slides over time only.
        # Applied to each EEG channel independently.
        # Input:  (B, 20, 64, 249)
        # After permute: (B, 64, 20, 249)
        self.temporal = nn.Sequential(
            nn.Conv2d(64, n_temporal, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(n_temporal),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_temporal, n_temporal, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(n_temporal),
            nn.ReLU(inplace=True),
        )
        # Output: (B, n_temporal, 20, 249)
        # Average pool over time to get one feature per channel
        self.temporal_pool = nn.AdaptiveAvgPool2d((64, 249))
        # Output after pool: (B, n_temporal, 64, 249)

        # === 2. SPATIAL BRANCH ===
        # Standard 2D convolutions over the (64 channels x 249 freqs) spectrogram.
        # Input:  (B, 20, 64, 249)
        self.spatial = nn.Sequential(
            nn.Conv2d(20, n_spatial, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_spatial),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_spatial, n_spatial, kernel_size=3, padding=1),
            nn.BatchNorm2d(n_spatial),
            nn.ReLU(inplace=True),
        )
        # Output: (B, n_spatial, 64, 249)

        # === 3. FUSION + NECK ===
        # Concatenate temporal and spatial features, then project to out_dim.
        # Input:  (B, n_temporal + n_spatial, 64, 249)
        self.neck = nn.Sequential(
            nn.Conv2d(n_temporal + n_spatial, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
        )
        # Output: (B, out_dim, 64, 249)

        # === 4. UPSAMPLE ===
        # Stretch to 64x64 for the Mamba decoder.
        self.upsample = nn.Upsample(size=(64, 64), mode='bilinear', align_corners=False)

    def forward(self, x):
        # x: (B, 20, 64, 249)

        # --- Temporal branch: process time first ---
        xt = x.permute(0, 2, 1, 3)          # (B, 64, 20, 249) - channels become the 'batch' dim
        xt = self.temporal(xt)               # (B, n_temporal, 20, 249)
        xt = self.temporal_pool(xt)          # (B, n_temporal, 64, 249)

        # --- Spatial branch: process channel-frequency ---
        xs = self.spatial(x)                 # (B, n_spatial, 64, 249)

        # --- Fuse and project ---
        x = torch.cat([xt, xs], dim=1)       # (B, n_temporal + n_spatial, 64, 249)
        x = self.neck(x)                     # (B, out_dim, 64, 249)
        x = self.upsample(x)                 # (B, out_dim, 64, 64)
        return x

# Quick sanity check
_probe = TSEncoder()
x_dummy = torch.randn(2, 20, 64, 249)
y = _probe(x_dummy)
print(f"TSE Encoder output shape: {tuple(y.shape)}")  # should be (2, 256, 64, 64)
print(f"Encoder parameters: {sum(p.numel() for p in _probe.parameters()):,}")

# %% ---------- cell 13 ----------
# ── RUN THIS CELL ON: CPU (copied from notebooks 02-04) ──

class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


def selective_scan_torch(u, delta, A, B, C, D, delta_bias):
    b, KD, L = u.shape
    K, N = B.shape[1], A.shape[1]
    d = KD // K
    delta = F.softplus(delta + delta_bias[None, :, None])
    keep = torch.exp(delta.unsqueeze(2) * A[None, :, :, None])
    write = ((delta * u).view(b, K, d, 1, L) * B.view(b, K, 1, N, L)).view(b, KD, N, L)
    read = C.view(b, K, 1, N, L)
    x = u.new_zeros(b, KD, N)
    ys = []
    for i in range(L):
        x = keep[..., i] * x + write[..., i]
        ys.append((x.view(b, K, d, N) * read[..., i]).sum(-1).view(b, KD))
    y = torch.stack(ys, dim=2)
    return y + u * D[None, :, None]


def selective_scan(u, delta, A, B, C, D, delta_bias, backend):
    if backend == "mamba_ssm" and _mamba_scan is not None:
        return _mamba_scan(u, delta, A, B, C, D, z=None, delta_bias=delta_bias,
                           delta_softplus=True, return_last_state=False)
    return selective_scan_torch(u, delta, A, B, C, D, delta_bias)


class PatchEmbed2D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        return self.norm(self.proj(x).permute(0, 2, 3, 1))


class PatchMerging2D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


def _pixel_expand(x, scale):
    B, H, W, C = x.shape
    c = C // (scale * scale)
    x = x.view(B, H, W, scale, scale, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H * scale, W * scale, c)


class PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=2, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim * 2
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        return self.norm(_pixel_expand(self.expand(x), self.dim_scale))


class Final_PatchExpand2D(nn.Module):
    def __init__(self, dim, dim_scale=4, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.dim_scale = dim_scale
        self.expand = nn.Linear(self.dim, dim_scale * self.dim, bias=False)
        self.norm = norm_layer(self.dim // dim_scale)

    def forward(self, x):
        return self.norm(_pixel_expand(self.expand(x), self.dim_scale))


class SS2D(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_min=0.001, dt_max=0.1,
                 dt_init_floor=1e-4, scan_backend="torch"):
        super().__init__()
        self.d_model, self.d_state = d_model, d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.scan_backend = scan_backend
        K = 4
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv2d = nn.Conv2d(self.d_inner, self.d_inner, kernel_size=d_conv, padding=(d_conv - 1) // 2,
                                groups=self.d_inner, bias=True)
        self.act = nn.SiLU()
        self.x_proj_weight = nn.Parameter(torch.stack(
            [nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False).weight for _ in range(K)], dim=0))
        dt_w, dt_b = [], []
        for _ in range(K):
            lin = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            nn.init.uniform_(lin.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
            dt = torch.exp(torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
            dt = dt.clamp(min=dt_init_floor)
            with torch.no_grad():
                lin.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            dt_w.append(lin.weight); dt_b.append(lin.bias)
        self.dt_projs_weight = nn.Parameter(torch.stack(dt_w, dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack(dt_b, dim=0))
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(K * self.d_inner, 1)
        self.A_logs = nn.Parameter(torch.log(A))
        self.Ds = nn.Parameter(torch.ones(K * self.d_inner))
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward_core(self, x):
        B, _, H, W = x.shape
        L, K = H * W, 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, 2, 3).contiguous().view(B, -1, L)], dim=1)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)
        x_dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)
        out_y = selective_scan(
            xs.float().reshape(B, -1, L), dts.contiguous().float().view(B, -1, L),
            -torch.exp(self.A_logs.float()), Bs.float(), Cs.float(), self.Ds.float(),
            self.dt_projs_bias.float().view(-1), backend=self.scan_backend,
        ).view(B, K, -1, L)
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
    def __init__(self, hidden_dim, drop_path=0.0, norm_layer=nn.LayerNorm, d_state=16, scan_backend="torch"):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state, scan_backend=scan_backend)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        return x + self.drop_path(self.self_attention(self.ln_1(x)))


class _VSSStage(nn.Module):
    def _run_blocks(self, x):
        for blk in self.blocks:
            if self.grad_checkpoint and self.training and x.requires_grad:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x


class VSSLayer(_VSSStage):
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
    def __init__(self, in_chans=3, num_classes=1, depths=(2, 2, 9, 2), depths_decoder=(2, 9, 2, 2),
                 dims=(96, 192, 384, 768), dims_decoder=(768, 384, 192, 96), d_state=16, drop_path_rate=0.2,
                 scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        n = len(depths)
        self.patch_embed = PatchEmbed2D(patch_size=4, in_chans=in_chans, embed_dim=dims[0])
        self.pos_drop = nn.Dropout(p=0.0)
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
        for layer in self.layers:
            skips.append(x)
            x = layer(x)
        for i, layer_up in enumerate(self.layers_up):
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


class fMRIDecoder(nn.Module):
    def __init__(self, in_dim=256, out_dim=30, scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        self.model = VMUNet(input_channels=in_dim, num_classes=out_dim,
                            scan_backend=scan_backend, grad_checkpoint=grad_checkpoint)

    def forward(self, x):
        return self.model(x)

# %% ---------- cell 15 ----------
# ── RUN THIS CELL ON: CPU ──

class EEGSpectrogram2fMRI_TSE(nn.Module):
    def __init__(self, in_dim=20, out_dim=30, hidden_dim=256,
                 n_temporal=32, n_spatial=32,
                 scan_backend="torch", grad_checkpoint=False):
        super().__init__()
        self.encoder = TSEncoder(
            n_temporal=n_temporal,
            n_spatial=n_spatial,
            out_dim=hidden_dim
        )
        self.decoder = fMRIDecoder(in_dim=hidden_dim, out_dim=out_dim,
                                   scan_backend=scan_backend, grad_checkpoint=grad_checkpoint)

    def forward(self, x):
        return self.decoder(self.encoder(x))

# Sanity check
_model = EEGSpectrogram2fMRI_TSE()
x = torch.randn(2, 20, 64, 249)
y = _model(x)
print(f"Full model output: {tuple(y.shape)}")  # should be (2, 30, 64, 64)
print(f"Total parameters: {sum(p.numel() for p in _model.parameters()):,}")
print(f"Encoder parameters: {sum(p.numel() for p in _model.encoder.parameters()):,}")
print(f"Decoder parameters: {sum(p.numel() for p in _model.decoder.parameters()):,}")

# %% ---------- cell 17 ----------
# ── RUN THIS CELL ON: GPU ──

if SCAN_BACKEND == "auto":
    SCAN_BACKEND = "mamba_ssm" if (HAVE_MAMBA_SSM and DEVICE.type == "cuda") else "torch"
if GRAD_CHECKPOINT == "auto":
    GRAD_CHECKPOINT = (DEVICE.type == "cuda")            # recompute-for-memory only pays off on a GPU
assert SCAN_BACKEND in ("torch", "mamba_ssm")
assert not (SCAN_BACKEND == "mamba_ssm" and not HAVE_MAMBA_SSM), "mamba_ssm is not installed"

def build_model():
    return EEGSpectrogram2fMRI_TSE(
        in_dim=eeg_shape[0], out_dim=fmri_shape[0], hidden_dim=OUT_DIM,
        n_temporal=N_TEMPORAL, n_spatial=N_SPATIAL,
        scan_backend=SCAN_BACKEND, grad_checkpoint=GRAD_CHECKPOINT).to(DEVICE)

print(f"TSE Encoder : temporal={N_TEMPORAL}, spatial={N_SPATIAL}, out_dim={OUT_DIM}")
print(f"Scan backend        : {SCAN_BACKEND}")
print(f"Gradient checkpoint : {GRAD_CHECKPOINT}")

# %% ---------- cell 19 ----------
# ── The loss function is needed here ──
def ssim_mse_loss(pred, target, lambda_ssim=0.5, lambda_mse=0.5):
    ssim = structural_similarity_index_measure(pred, target, data_range=1.0)
    return lambda_ssim * (1.0 - ssim) + lambda_mse * F.mse_loss(pred, target)

# ── RUN THIS CELL ON: GPU ──

probe = build_model()
n_params = sum(p.numel() for p in probe.parameters())
n_enc = sum(p.numel() for p in probe.encoder.parameters())
print(f"Parameters : {n_params:,}   (encoder {n_enc:,}  |  decoder {n_params - n_enc:,})")

probe_opt = torch.optim.AdamW(probe.parameters(), lr=1e-5)
probe_batches = Batches(torch.arange(min(3 * BATCH_SIZE, N_TOTAL)), BATCH_SIZE, shuffle=False)
if DEVICE.type == "cuda":
    torch.cuda.reset_peak_memory_stats()

try:
    probe.train()
    times = []
    for eeg, fmri in probe_batches:
        t0 = time.time()
        out = probe(eeg)
        ssim_mse_loss(out, fmri).backward()
        probe_opt.step(); probe_opt.zero_grad()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.time() - t0)

    print(f"Input      : {tuple(eeg.shape)}   values {eeg.min().item():.2f} to {eeg.max().item():.2f}")
    print(f"Output     : {tuple(out.shape)}")
    sec = min(times)
    print(f"Speed      : {sec:.2f} s per batch")
    if DEVICE.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU memory : {peak:.1f} GB peak of {total:.1f} GB" + ("   <- tight; consider BATCH_SIZE 8, ACCUM_STEPS 4" if peak > 0.9 * total else ""))
    n_train = n_per * (len(ALL_SUBJECTS) - len(FOLDS[0]))
    est_h = sec * math.ceil(n_train / BATCH_SIZE) * EPOCHS / 3600
    if not SMOKE_TEST:
        print(f"Estimate   : about {est_h:.1f} hours for one fold of {EPOCHS} epochs (plus a little for testing each epoch)")
except RuntimeError as err:
    if "out of memory" in str(err).lower():
        print("OUT OF GPU MEMORY at this batch size.")
        print("In Step 2 set  BATCH_SIZE = 8  and  ACCUM_STEPS = 4,  then restart the kernel and run again.")
    raise
finally:
    del probe, probe_opt
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# %% ---------- cell 21 ----------
# ── These functions are called during GPU training ──

def ssim_mse_loss(pred, target, lambda_ssim=0.5, lambda_mse=0.5):
    ssim = structural_similarity_index_measure(pred, target, data_range=1.0)
    return lambda_ssim * (1.0 - ssim) + lambda_mse * F.mse_loss(pred, target)


def make_lr_schedule(optimizer, warmup_steps, total_steps, num_cycles):
    def factor(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        if progress >= 1.0:
            return 0.0
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * ((num_cycles * progress) % 1.0))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def schedule_lengths(n_batches):
    updates_per_epoch = math.ceil(n_batches / ACCUM_STEPS)
    cycles = max(1, EPOCHS // 10)
    planned = n_batches * EPOCHS if LR_SCHEDULE == "repo" else updates_per_epoch * EPOCHS
    return planned, cycles, updates_per_epoch


def train_one_epoch(model, optimizer, scheduler, batches, accum_steps, on_step=None):
    model.train()
    n_batches = len(batches)
    running, lrs = [], []
    for idx, (eeg, fmri) in enumerate(batches):
        loss = ssim_mse_loss(model(eeg), fmri)
        (loss / accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if (idx + 1) % accum_steps == 0 or (idx + 1) == n_batches:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        running.append(loss.item())
        lrs.append(scheduler.get_last_lr()[0])
        if on_step is not None:
            on_step(idx, n_batches, running[-1], lrs[-1])
    return running, lrs

# %% ---------- cell 23 ----------
@torch.no_grad()
def predict(model, rows, batch_size=16, eeg_rows=None):
    """Run the model over the given rows. Returns predictions on the CPU, shape (n, 30, 64, 64).
    `eeg_rows` lets us deliberately feed the EEG of DIFFERENT rows (used for a control test later)."""
    model.eval()
    src = rows if eeg_rows is None else eeg_rows
    out = []
    for s in range(0, len(src), batch_size):
        eeg = normalise_eeg(EEG_ALL[src[s : s + batch_size]].to(DEVICE))
        out.append(model(eeg).float().cpu())
    return torch.cat(out)


@torch.no_grad()
def score_volumes(pred, target, chunk=64):
    """Per-volume SSIM and PSNR. pred and target: (n, 30, 64, 64). Returns two arrays of length n."""
    ssim, psnr = [], []
    for s in range(0, len(pred), chunk):
        p, t = pred[s : s + chunk].to(DEVICE), target[s : s + chunk].to(DEVICE)
        ssim.append(structural_similarity_index_measure(p, t, data_range=1.0, reduction="none").cpu())
        mse = ((p - t) ** 2).flatten(1).mean(1)
        rng = t.flatten(1).max(1).values - t.flatten(1).min(1).values        # 1.0 for our targets
        psnr.append((10 * torch.log10(rng ** 2 / mse)).cpu())
    return torch.cat(ssim).numpy(), torch.cat(psnr).numpy()


def run_fold(test_subjects):
    # Keep this score helper local to the training function. This avoids a NameError
    # if cells are run out of order or a notebook kernel has stale global state.
    @torch.no_grad()
    def epoch_test_ssim(model, batches):
        model.eval()
        batch_scores = []
        for eeg, fmri in batches:
            pred = model(eeg)
            batch_scores.append(
                structural_similarity_index_measure(pred.float(), fmri, data_range=1.0).item()
            )
        return float(np.mean(batch_scores))

    train_subjects = [s for s in ALL_SUBJECTS if s not in test_subjects]
    assert all(s in ALL_SUBJECTS for s in test_subjects), f"{test_subjects} not all in {ALL_SUBJECTS}"
    assert train_subjects, "No training subjects left."

    train_rows, test_rows = rows_of(train_subjects), rows_of(test_subjects)
    if SMOKE_TEST:                                   # a handful of examples only
        train_rows, test_rows = train_rows[:8], test_rows[:6]

    fold_dir = RUN_DIR / ("test_" + "-".join(test_subjects))
    fold_dir.mkdir(parents=True, exist_ok=True)

    # Same seed -> same starting weights and same shuffling order every time.
    # (The repo defines a --seed option but never applies it; we do, so runs can be repeated.)
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = build_model()
    train_batches = Batches(train_rows, BATCH_SIZE, shuffle=True, seed=SEED)
    test_batches  = Batches(test_rows,  BATCH_SIZE, shuffle=False)

    planned, cycles, _ = schedule_lengths(len(train_batches))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)          # weight decay 0.01 (AdamW default)
    scheduler = make_lr_schedule(optimizer, WARMUP_STEPS, planned, cycles)

    history = {"epoch": [], "train_loss": [], "lr": [], "test_ssim": [], "seconds": []}
    best_ssim, best_epoch, start_epoch = -1.0, -1, 0

    # ----- continue an interrupted run -----
    last_path = fold_dir / "last.pt"
    if RESUME and last_path.exists():
        state = torch.load(last_path, map_location=DEVICE)
        model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"]); train_batches.rng.set_state(state["shuffle_rng"])
        history, best_ssim, best_epoch = state["history"], state["best_ssim"], state["best_epoch"]
        start_epoch = state["epoch"] + 1
        print(f"Resuming {fold_dir.name} from epoch {start_epoch + 1} (best SSIM so far {best_ssim:.4f})")

    config = dict(test_subjects=test_subjects, train_subjects=train_subjects, epochs=EPOCHS, batch_size=BATCH_SIZE,
                  accum_steps=ACCUM_STEPS, lr=LR, warmup_steps=WARMUP_STEPS, seed=SEED, lr_schedule=LR_SCHEDULE,
                  scan_backend=SCAN_BACKEND, grad_checkpoint=bool(GRAD_CHECKPOINT),
                  eeg_min=EEG_MIN, eeg_max=EEG_MAX, n_train=len(train_rows), n_test=len(test_rows),
                  torch=torch.__version__, smoke_test=SMOKE_TEST)
    (fold_dir / "config.json").write_text(json.dumps(config, indent=2))

    print(f"Fold {fold_dir.name}:  train on {len(train_subjects)} subjects ({len(train_rows):,} pairs), "
          f"test on {test_subjects} ({len(test_rows)} pairs), {len(train_batches)} batches per epoch")
    print(f"{'epoch':>6}{'train loss':>12}{'test SSIM':>11}{'best':>9}{'lr':>10}{'min':>7}   remaining")

    def progress(idx, n, loss, lr):                       # a sign of life during the very first epoch
        if epoch == start_epoch and idx in (9, 49) and not SMOKE_TEST:
            print(f"        ... batch {idx+1}/{n}, loss {loss:.4f}")

    for epoch in range(start_epoch, EPOCHS):
        t0 = time.time()
        losses, lrs = train_one_epoch(model, optimizer, scheduler, train_batches, ACCUM_STEPS, on_step=progress)
        ssim_now = epoch_test_ssim(model, test_batches)
        took = time.time() - t0

        history["epoch"].append(epoch + 1);  history["train_loss"].append(float(np.mean(losses)))
        history["lr"].append(lrs[-1]);       history["test_ssim"].append(ssim_now); history["seconds"].append(took)

        is_best = ssim_now > best_ssim
        if is_best:
            best_ssim, best_epoch = ssim_now, epoch + 1
            torch.save(model.state_dict(), fold_dir / "best_model.pth")
        if (epoch + 1) % SAVE_EVERY == 0:
            torch.save(model.state_dict(), fold_dir / f"epoch_{epoch+1:03d}.pth")

        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "shuffle_rng": train_batches.rng.get_state(), "history": history, "best_ssim": best_ssim,
                    "best_epoch": best_epoch, "epoch": epoch}, last_path)
        (fold_dir / "history.json").write_text(json.dumps(history, indent=2))

        left = (EPOCHS - epoch - 1) * float(np.mean(history["seconds"])) / 60
        print(f"{epoch+1:>6}{history['train_loss'][-1]:>12.4f}{ssim_now:>11.4f}{best_ssim:>9.4f}{lrs[-1]:>10.1e}"
              f"{took/60:>7.1f}   {left/60:.1f} h" + ("   *best" if is_best else ""))

    torch.save(model.state_dict(), fold_dir / "final_model.pth")
    print(f"Done. Best test SSIM {best_ssim:.4f} at epoch {best_epoch}. Saved in {fold_dir}\n")
    return fold_dir


FOLD_DIRS = []
for fold in FOLDS:
    FOLD_DIRS.append(run_fold(fold))

# %% ---------- cell 25 ----------
# ── RUN THIS CELL ON: GPU ──

def voxel_tracking(pred, target, brain):
    p = pred[:, brain].double();  t = target[:, brain].double()
    p = p - p.mean(0);            t = t - t.mean(0)
    r = (p * t).sum(0) / (p.norm(dim=0) * t.norm(dim=0) + 1e-12)
    return float(r.median())


def evaluate_fold(fold_dir):
    cfg = json.loads((fold_dir / "config.json").read_text())
    test_rows, train_rows = rows_of(cfg["test_subjects"]), rows_of(cfg["train_subjects"])
    if cfg["smoke_test"]:
        train_rows, test_rows = train_rows[:8], test_rows[:6]
    target = FMRI_ALL[test_rows]
    n = len(test_rows)

    model = build_model()
    preds = {}
    for label, fname in [("model (best epoch)", "best_model.pth"), ("model (last epoch)", "final_model.pth")]:
        model.load_state_dict(torch.load(fold_dir / fname, map_location=DEVICE))
        preds[label] = predict(model, test_rows)

    train_mean = torch.zeros(FMRI_ALL.shape[1:], dtype=torch.float64)
    for s in range(0, len(train_rows), 512):
        train_mean += FMRI_ALL[train_rows[s : s + 512]].double().sum(0)
    preds["average training brain"] = (train_mean / len(train_rows)).float().expand(n, -1, -1, -1)

    preds["this person's own average"] = target.mean(0, keepdim=True).expand(n, -1, -1, -1)

    model.load_state_dict(torch.load(fold_dir / "best_model.pth", map_location=DEVICE))
    preds["model, wrong EEG"] = predict(model, test_rows, eeg_rows=torch.roll(test_rows, n // 2))

    brain = target.mean(0) > 0.15
    results = {}
    print(f"\n{fold_dir.name}   ({n} test volumes, {int(brain.sum()):,} brain voxels)")
    print(f"{'':<28}{'SSIM':>16}{'PSNR (dB)':>16}{'tracking':>11}")
    print("-" * 71)
    for label, p in preds.items():
        ssim, psnr = score_volumes(p, target)
        constant = "average" in label
        track = float("nan") if constant else voxel_tracking(p, target, brain)
        results[label] = dict(ssim_mean=float(ssim.mean()), ssim_std=float(ssim.std()),
                              psnr_mean=float(psnr.mean()), psnr_std=float(psnr.std()), tracking=track)
        print(f"{label:<28}{ssim.mean():>9.4f} ± {ssim.std():.3f}{psnr.mean():>9.2f} ± {psnr.std():.2f}"
              + (f"{'-':>11}" if constant else f"{track:>11.3f}"))
    print("-" * 71)
    gain = results["model (best epoch)"]["ssim_mean"] - results["average training brain"]["ssim_mean"]
    drop = results["model (best epoch)"]["ssim_mean"] - results["model, wrong EEG"]["ssim_mean"]
    print(f"SSIM gained over a generic brain          : {gain:+.4f}")
    print(f"SSIM lost when the EEG is from the wrong moment : {drop:+.4f}")

    (fold_dir / "results.json").write_text(json.dumps(results, indent=2))
    return preds, target, results


EVAL = {d.name: evaluate_fold(d) for d in FOLD_DIRS}

# %% ---------- cell 27 ----------
# ── Collect results from all finished folds ──
rows = []
for res_path in sorted(RUN_DIR.glob("test_*/results.json")):
    r = json.loads(res_path.read_text())
    rows.append((res_path.parent.name.replace("test_", ""), r))

if rows:
    keys = ["model (best epoch)", "model (last epoch)", "average training brain", "model, wrong EEG"]
    print(f"{'test subject':<14}" + "".join(f"{k:>26}" for k in keys))
    print("-" * (14 + 26 * len(keys)))
    for name, r in rows:
        print(f"{name:<14}" + "".join(f"{r[k]['ssim_mean']:>26.4f}" for k in keys))
    print("-" * (14 + 26 * len(keys)))
    if len(rows) > 1:
        print(f"{'mean':<14}" + "".join(f"{np.mean([r[k]['ssim_mean'] for _, r in rows]):>26.4f}" for k in keys))
        print(f"{'std over folds':<14}" + "".join(f"{np.std([r[k]['ssim_mean'] for _, r in rows]):>26.4f}" for k in keys))
    print(f"\n{len(rows)} fold(s) finished.")
else:
    print("No finished folds yet.")
