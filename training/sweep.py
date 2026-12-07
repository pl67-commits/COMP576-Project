"""One-setting-at-a-time sweep, repeated over seeds, scored on the validation split.

    python -m training.sweep --param tau --values 0.05 0.1 0.2 0.5
    python -m training.sweep --param lam --values 0 0.1 1 10
    python -m training.sweep --param crop-gap --values 0 64 --epochs 100   # extra flags go to train.py

Every value is trained once per seed (default 3 seeds), saved in
checkpoints/sweep_<param>_<value>_s<seed>/. The summary, with the mean and spread
over seeds, goes to results/sweep_<param>.csv.

NOTE:   make sure to compare runs on val top-1, not on loss: the loss scale changes 
        with tau and lambda. 
"""
import argparse
import pandas as pd
from common.config import RESULTS_DIR
from training.train import main as train_main


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--param", required=True, help="train.py option without dashes, e.g. tau or batch-size")
    p.add_argument("--values", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 9])
    args, passthrough = p.parse_known_args()

    rows = []
    for value in args.values:
        for seed in args.seeds:
            run_name = f"sweep_{args.param}_{value}_s{seed}"
            print(f"\n=== {args.param} = {value}, seed {seed} ===")
            best = train_main(passthrough + [f"--{args.param}", value, "--seed", str(seed),
                                             "--run-name", run_name])
            rows.append({args.param: value, "seed": seed, "best_epoch": best["epoch"],
                         "beat_top1": best["beat_top1"], "flow_top1": best["flow_top1"],
                         "mean_top1": (best["beat_top1"] + best["flow_top1"]) / 2,
                         "beat_std": best["beat_std"], "flow_std": best["flow_std"]})

    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS_DIR / f"sweep_{args.param}_runs.csv", index=False)
    summary = (runs.groupby(args.param, sort=False)[["beat_top1", "flow_top1", "mean_top1", "best_epoch"]]
               .agg(["mean", "std"]))
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    out = RESULTS_DIR / f"sweep_{args.param}.csv"
    summary.to_csv(out)
    print("\n" + summary.to_string(float_format=lambda x: f"{x:.3f}"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
