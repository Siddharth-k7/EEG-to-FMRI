"""
predict.py - deployment-time inference for the EEG -> fMRI model.

Project : EEG to fMRI volume synthesis (Spec2VolCAMU-Net, NODDI)
Author  : Siddharth Kancharla (S20240030402)
Guide   : Rafi Sir

Everything needed to go from raw EEG voltages to a predicted fMRI volume lives
in this one file plus spec2vol_model.py and best_model.pth. No notebook, no
repo, no mamba_ssm install.

Two ways to use it
------------------

1. From an .h5 file made by notebook 01 (EEG already preprocessed):

       python predict.py --h5 NODDI_h5/44.h5 --index 137 --out pred.npy

2. From inside your own code, starting from raw EEG:

       from predict import load_model, eeg_raw_to_model_input, predict_volume

       model = load_model()                                  # once, at startup
       x     = eeg_raw_to_model_input(raw_eeg)               # (64, >=43.2 s @ 250 Hz)
       vol   = predict_volume(model, x)                      # (30, 64, 64) in 0-1

What the model expects
----------------------
  input  : (N, 20, 64, 249) float32 in 0-1
           20 consecutive 2.16 s EEG windows, 64 channels, 249 FFT bins
  output : (N, 30, 64, 64) float32, unbounded - clip to 0-1 for display

Read deploy_config.json for every constant used below.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from spec2vol_model import Spectrogram2fMRI

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "deploy_config.json").read_text())


def default_weights():
    """Find best_model.pth. Prefer a copy sitting next to this file; otherwise
    fall back to the original in runs/test_44/ (184 MB - it is not duplicated
    into this folder by default, to keep the bundle small)."""
    for p in (HERE / "best_model.pth",
              HERE.parent.parent / "runs" / "test_44" / "best_model.pth"):
        if p.exists():
            return p
    raise FileNotFoundError(
        "best_model.pth not found. Copy it next to predict.py:\n"
        "    cp ../../runs/test_44/best_model.pth .\n"
        "or pass --weights /path/to/best_model.pth")

# ---- constants, straight out of deploy_config.json -------------------------
SFREQ = CFG["preprocessing"]["eeg_sampling_rate_hz"]        # 250 Hz
TR = CFG["preprocessing"]["tr_seconds"]                     # 2.16 s
WIN = CFG["preprocessing"]["fft_window_samples"]            # 540 samples
F_LIMIT = CFG["preprocessing"]["fft_bins_kept"][1]          # 249 bins
N_WIN = CFG["preprocessing"]["interval_eeg_windows"]        # 20 windows of history
EEG_MIN = CFG["normalisation_constants"]["eeg_min"]
EEG_MAX = CFG["normalisation_constants"]["eeg_max"]


# ---------------------------------------------------------------------------
# 1. Load the model
# ---------------------------------------------------------------------------
def load_model(weights=None, device=None, scan_backend="torch"):
    """Build the network and pour the trained weights into it.

    Call this ONCE at start-up and keep the returned object - building the
    model and reading 184 MB of weights takes a few seconds.
    """
    weights = Path(weights) if weights else default_weights()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = Spectrogram2fMRI(scan_backend=scan_backend, grad_checkpoint=False, fast_attention=True)
    state = torch.load(weights, map_location="cpu")
    model.load_state_dict(state, strict=True)   # strict=True: refuse a mismatched checkpoint
    model.to(device).eval()                     # eval mode: no dropout, no drop-path
    return model


# ---------------------------------------------------------------------------
# 2. Raw EEG -> model input
# ---------------------------------------------------------------------------
def eeg_raw_to_model_input(raw, n_windows=N_WIN):
    """Turn raw EEG voltages into one model input of shape (n_windows, 64, 249).

    raw : array (64 channels, n_samples) at 250 Hz, artifact-corrected,
          channels in the recording order of the NODDI cap (index 31 = ECG).
          Needs at least n_windows * 540 = 10,800 samples (43.2 s).
          Only the LAST n_windows * 540 samples are used, so you can pass a
          longer buffer and the function takes the most recent history.

    The three steps are exactly standardisation steps 3, 4 and 5 of training.
    """
    raw = np.asarray(raw, dtype=np.float32)
    assert raw.ndim == 2 and raw.shape[0] == 64, f"expected (64, n_samples), got {raw.shape}"
    need = n_windows * WIN
    assert raw.shape[1] >= need, f"need at least {need} samples ({need / SFREQ:.1f} s), got {raw.shape[1]}"
    raw = raw[:, -need:]                                   # keep the most recent 43.2 s

    # step 3 - cut into back-to-back 2.16 s windows and take the FFT magnitude
    win = raw.reshape(64, n_windows, WIN)                  # (64, 20, 540)
    spec = np.abs(np.fft.fft(win, axis=-1))[..., 1:F_LIMIT + 1]   # drop bin 0 (DC), keep 1..249

    # step 4 - z-score ACROSS THE 64 CHANNELS, per (window, frequency) cell
    mu = spec.mean(axis=0, keepdims=True)
    sd = spec.std(axis=0, keepdims=True)
    spec = (spec - mu) / (sd + 1e-10)

    # step 5 - global min-max to 0-1 with the two training constants
    spec = (spec - EEG_MIN) / (EEG_MAX - EEG_MIN)

    # (64, 20, 249) -> (20, 64, 249): windows first, as the model wants
    return np.transpose(spec, (1, 0, 2)).astype(np.float32)


def normalise_stored_eeg(eeg_z):
    """For EEG that is ALREADY z-scored (what notebook 01 writes into the .h5
    files): only standardisation step 5 is left to do."""
    return (np.asarray(eeg_z, dtype=np.float32) - EEG_MIN) / (EEG_MAX - EEG_MIN)


# ---------------------------------------------------------------------------
# 3. Predict
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict_volume(model, x, clip=True):
    """x : (20, 64, 249) or (N, 20, 64, 249) already in 0-1.
    Returns (30, 64, 64) or (N, 30, 64, 64) as a numpy array.

    The network has no sigmoid, so a few voxels come out slightly below 0 or
    above 1. clip=True squeezes them back into the 0-1 range the targets use.
    """
    x = torch.as_tensor(np.asarray(x, dtype=np.float32))
    single = x.ndim == 3
    if single:
        x = x[None]
    device = next(model.parameters()).device
    out = model(x.to(device)).float().cpu().numpy()
    if clip:
        out = np.clip(out, 0.0, 1.0)
    return out[0] if single else out


# ---------------------------------------------------------------------------
# 4. Command line
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Predict an fMRI volume from EEG.")
    ap.add_argument("--h5", help="a subject .h5 file written by notebook 01")
    ap.add_argument("--npy", help="raw EEG as a .npy array of shape (64, n_samples) at 250 Hz")
    ap.add_argument("--index", type=int, default=0, help="which pair to predict from the .h5 file")
    ap.add_argument("--weights", default=None, help="path to best_model.pth (found automatically if left out)")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if present)")
    ap.add_argument("--out", default="prediction.npy", help="where to write the (30,64,64) volume")
    args = ap.parse_args()

    if not args.h5 and not args.npy:
        ap.error("give either --h5 or --npy")

    print("loading model ...")
    model = load_model(args.weights, device=args.device)
    print(f"  on {next(model.parameters()).device}, {sum(p.numel() for p in model.parameters()):,} parameters")

    if args.h5:
        import h5py
        with h5py.File(args.h5, "r") as f:
            x = normalise_stored_eeg(f["eeg"][args.index])      # (20, 64, 249)
            target = f["fmri"][args.index] if "fmri" in f else None
    else:
        x = eeg_raw_to_model_input(np.load(args.npy))
        target = None

    pred = predict_volume(model, x)
    np.save(args.out, pred)
    print(f"wrote {args.out}  shape {pred.shape}  range {pred.min():.3f} to {pred.max():.3f}")

    if target is not None:
        mse = float(((pred - target) ** 2).mean())
        psnr = 10 * np.log10(1.0 / mse)
        print(f"against the real volume:  MSE {mse:.5f}   PSNR {psnr:.2f} dB")


if __name__ == "__main__":
    main()
