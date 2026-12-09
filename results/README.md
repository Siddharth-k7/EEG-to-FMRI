# results/

Everything produced by the first completed GPU run of the EEG -> fMRI project, in one place.

Siddharth Kancharla · S20240030402 · under Rafi Sir
Run: fold `test_44` (subject 44 held out, 15 subjects trained), 50 epochs, 28.5 hours.

```
results/
├── README.md                     this file
├── results_summary.md            START HERE - the numbers and what they mean
├── metrics.json                  all metrics + the run config, machine-readable
├── training_history.csv          per-epoch loss, learning rate, test SSIM, seconds
├── training_history.json         the same, as written by the training loop
├── figures/
│   ├── training_curves.png       loss and test SSIM over 50 epochs
│   ├── ssim_vs_baselines.png     model against the three control baselines
│   └── predictions_test44.png    real / predicted / error, six slices
└── deploy/                       the trained model, ready to run elsewhere
    ├── README.md                 how to use it
    ├── best_model.pth            184 MB, the weights
    ├── spec2vol_model.py         model definition, needs only torch
    ├── predict.py                raw EEG -> fMRI volume
    └── deploy_config.json        every constant the model depends on
```

## The one-line result

SSIM 0.729 on the held-out subject - above the paper's 0.693, and **below** the 0.731 you get by
predicting the average training brain with no EEG at all. Feeding the model the wrong EEG changes
the score by 0.00009. The implementation is verified correct; the model, on this fold, has learned
anatomy rather than an EEG-to-BOLD mapping. `results_summary.md` works through why.

## Where the originals are

Nothing here is deleted from `runs/test_44/` - this folder is a curated copy. The per-epoch
checkpoints (`epoch_010.pth` ... `epoch_050.pth`), the resume file (`last.pt`, 552 MB) and
`final_model.pth` (last epoch, SSIM 0.678) stay in `runs/test_44/`.
