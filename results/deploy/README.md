# Deployment bundle

The trained EEG -> fMRI model, packaged so it runs without the notebooks, without the
NODDI dataset and without cloning anything.

Siddharth Kancharla · S20240030402 · under Rafi Sir

## What is in here

| file | what |
|---|---|
| `best_model.pth` | the trained weights. **Not duplicated here** - 184 MB, so it is read from `../../runs/test_44/best_model.pth`, which `predict.py` finds by itself. Plain PyTorch `state_dict`, 455 float32 tensors, SHA-256 `c0799538...`. Copy it in with `cp ../../runs/test_44/best_model.pth .` if you want this folder to be self-contained |
| `spec2vol_model.py` | the model definition, lifted out of notebook 02. Only needs `torch` |
| `predict.py` | load the weights, preprocess EEG, get a volume. Importable and runnable from the command line |
| `deploy_config.json` | every constant: normalisation numbers, shapes, preprocessing recipe, training settings |

## Install

```bash
pip install torch numpy h5py        # h5py only if you read .h5 files
```

No `mamba_ssm`. The selective scan is pure PyTorch. If `mamba_ssm` happens to be installed on a
CUDA machine you can pass `scan_backend="mamba_ssm"` for speed - the numbers are the same.

## Use it in three lines

```python
from predict import load_model, eeg_raw_to_model_input, predict_volume

model = load_model()                       # once at startup, takes a few seconds
x     = eeg_raw_to_model_input(raw_eeg)    # raw_eeg: (64 channels, >=10800 samples @ 250 Hz)
vol   = predict_volume(model, x)           # (30, 64, 64) float32 in 0-1
```

Or from the command line:

```bash
python predict.py --h5 NODDI_h5/44.h5 --index 137 --out pred.npy
python predict.py --npy my_eeg.npy --device cpu --out pred.npy
```

## The contract

| | shape | range |
|---|---|---|
| input | `(N, 20, 64, 249)` | 0 to 1 |
| output | `(N, 30, 64, 64)` | unbounded - clip to 0-1 |

Input axes: 20 consecutive 2.16 s EEG windows (43.2 s of history), 64 channels (index 31 is the
ECG lead, kept on purpose), 249 FFT magnitude bins from 0.46 to 115.3 Hz.
Output axes: 30 axial slices, 64 x 64 voxels of 3.28 x 3.28 x 3.00 mm.

The preprocessing inside `eeg_raw_to_model_input` must not be changed - the weights were trained
on exactly this recipe:

1. cut the EEG into back-to-back 540-sample (2.16 s) windows
2. FFT magnitude per window, keep bins 1 to 249 (bin 0 is DC)
3. z-score **across the 64 channels**, per (window, frequency) cell
4. global min-max with `eeg_min = -3.904907`, `eeg_max = 7.937205`

Both constants are in `deploy_config.json`. Hard-coding different ones silently breaks the model.

## The honest warning before you deploy this

Read `../results_summary.md` first. On the held-out subject this checkpoint scores SSIM 0.729,
which is **the same score it gets when fed the wrong EEG** (0.729) and slightly below a constant
prediction that never sees EEG at all (0.731). The checkpoint produces an anatomically plausible
average brain, not a reconstruction of what the person's brain was doing at that moment.

It is correct to deploy this as a working reference implementation of the published architecture,
and as the baseline that the next experiments are measured against. It is not correct to present
its output as a brain scan recovered from EEG.

## Loading into the reference implementation

The module and parameter names were kept identical to the paper's released code, so:

```python
from model import Spectrogram2fMRI            # the reference repo's class
m = Spectrogram2fMRI()
m.load_state_dict(torch.load("best_model.pth"))   # loads strict=True, 455/455 keys
```

works, and a checkpoint produced by that code loads into `spec2vol_model.py` the same way.
