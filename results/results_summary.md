# Results - EEG to fMRI volume synthesis

Siddharth Kancharla · S20240030402 · under Rafi Sir
Fold: test subject **44**, trained on the other 15 subjects (NODDI, 16 subjects, resting state).

---

## 1. The run

| | |
|---|---|
| training pairs | 4,110 (15 subjects x 274) |
| test pairs | 274 (subject 44, never seen in training) |
| epochs | 50 |
| wall-clock time | 28.5 hours (about 35 min per epoch) |
| parameters | 45,927,230 - encoder 1.26 M, decoder 44.66 M |
| optimiser | AdamW, lr 1e-3, weight decay 0.01, batch 16 x 2 accumulation, grad clip 1.0 |
| loss | 0.5 (1 - SSIM) + 0.5 MSE |
| best epoch | 9 of 50 |

![training curves](figures/training_curves.png)

The training loss falls from 0.43 to 0.058 and keeps falling. The test SSIM peaks at
**epoch 9** and then slides down for the remaining 41 epochs. That shape - train still
improving while test is already getting worse - is textbook overfitting to the 15 training
subjects. The two bumps at epochs 21 and 41 are the learning-rate hard restarts.

---

## 2. The numbers

| what is predicted | SSIM | PSNR (dB) | tracking |
|---|---|---|---|
| **model, best epoch (9)** | **0.7291 ± 0.0073** | 21.12 ± 0.13 | -0.0008 |
| model, last epoch (50) | 0.6784 ± 0.0065 | 21.42 ± 0.20 | 0.0052 |
| **average training brain** (no EEG at all) | **0.7311 ± 0.0028** | 21.90 ± 0.18 | - |
| model fed the **wrong EEG** | 0.7290 ± 0.0071 | 21.12 ± 0.15 | 0.0038 |
| subject 44's own average volume (ceiling) | 0.9699 ± 0.0043 | 38.11 ± 1.99 | - |

Paper's published number for the same model on NODDI: SSIM 0.693 ± 0.048, PSNR 20.80 dB,
averaged over all 16 folds. Earlier E2fNet: 0.605.

![SSIM against the baselines](figures/ssim_vs_baselines.png)

---

## 3. What these numbers actually say

**The headline SSIM is good. The headline SSIM is also meaningless on its own.**

0.7291 sits comfortably above the paper's 0.693. If the report stopped at that row it would
read as a successful replication, slightly better than published. Three control rows say
otherwise:

- **Against no EEG at all (0.7311).** Predicting the *same constant volume* for all 274 test
  moments - the average of every training volume, which has never seen a single EEG sample -
  scores **0.002 higher** than the trained model. The 46-million-parameter network, after 28.5
  hours on a GPU, is very slightly worse than a single stored picture.
- **Against the wrong EEG (0.7290).** Feeding the model EEG from about five minutes away in
  the same recording changes the score by **0.00009**. The prediction barely depends on which
  EEG goes in. That is the decisive test: a model that genuinely reads the EEG must lose
  accuracy when the EEG is scrambled.
- **Tracking is zero** (-0.0008). This is the correlation between predicted and real
  voxel-wise change over time. The model does not follow the brain as it changes; it draws the
  same thing every time.

The prediction images say the same thing visually:

![predictions](figures/predictions_test44.png)

Top row is the real scan, middle is the model's output, bottom is the absolute error. The
model's output is a soft, blurry, anatomically plausible brain with none of the fine
structure. The error concentrates in a bright ring around the skull edge, exactly what you get
when a smooth average shape is laid over a sharp real one.

**Why SSIM is so forgiving here.** Every brain looks like every other brain, and roughly 60%
of each 64 x 64 x 30 volume is empty background that any prediction gets right for free. The
ceiling row makes the scale concrete: subject 44's *own* average volume scores 0.97. So the
useful range is not 0 to 1, it is roughly 0.73 (know nothing) to 0.97 (know the person but not
the moment). The model sits at the bottom of that range.

**Best-epoch selection is optimistic.** The "best" checkpoint is the epoch with the highest
SSIM *on the test subject* - the published protocol, but it means the test subject influenced
model selection. The honest no-peeking number is the last epoch: 0.6784, below both the
average-brain baseline and the paper's figure.

---

## 4. Conclusion for the report

The implementation is correct - it was checked tensor by tensor against the reference code
(455/455 weight tensors match, outputs agree to 6e-6, the preprocessing output is bit-identical,
the training loop reproduces the reference loop weight-for-weight). The reported SSIM of the
published method is reproducible on this fold.

What is **not** reproducible is the claim implied by that number. On this fold, with the
controls in place, the model has learned the average shape of a brain and not a mapping from
EEG to BOLD. This is a limitation of the task-plus-metric, not a bug in the code: the loss
function rewards getting the generic anatomy right far more than it rewards getting the
moment-to-moment variation right, so gradient descent finds the average brain and stops.

**Caveat on scope.** This is one fold of 16. A single fold can sit 0.05 either side of the
leave-one-subject-out average, so the SSIM figure is a sanity check and not a replication. The
control results are stronger than that, though: a gap of 0.00009 between real and scrambled
EEG is not fold noise.

---

## 5. Files in this folder

| file | what |
|---|---|
| `results_summary.md` | this document |
| `metrics.json` | every number above, machine-readable |
| `training_history.csv` / `.json` | per-epoch loss, learning rate, test SSIM, seconds |
| `figures/training_curves.png` | loss and test SSIM over 50 epochs |
| `figures/ssim_vs_baselines.png` | model against the three control baselines |
| `figures/predictions_test44.png` | real / predicted / error, six slices |
| `deploy/` | everything needed to run the trained model elsewhere - see `deploy/README.md` |
