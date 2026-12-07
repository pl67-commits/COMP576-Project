# Hyperparameter sweeps

Each value was trained with seeds 7, 8 and 9 for 100 epochs and scored by
validation top-1 at the best checkpoint. `sweep_<param>.csv` holds the mean and
spread across seeds; `sweep_<param>_runs.csv` holds each run.

| Sweep | Values | Held fixed |
|---|---|---|
| crop-gap | 0, 64 | τ 0.1, λ 0.1, crop 64 |
| tau | 0.05, 0.1, 0.2, 0.5 | crop-gap 64, λ 0.1, crop 64 |
| lam | 0, 1, 10 | crop-gap 64, τ 0.1, crop 64 |
| crop | 32, 64 | crop-gap 64, τ 0.1, λ 0.1 |

All other settings: batch 128, lr 1e-3, dim 128, vocal threshold 0.1.
Final model: crop 64, crop-gap 64, τ 0.1, λ 0 (the current train.py defaults).