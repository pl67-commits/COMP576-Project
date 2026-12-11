"""Are the tracks with near-identical beat embeddings the ones without drums?

This file is expected to be run from the repo root, after recommendation.embed:
    python -m evaluation.drumless_check
    python -m evaluation.drumless_check --sim 0.98 --min-dupes 3

Steps:
  1. Find tracks whose beat embedding is a near-copy (cosine >= --sim) of at
     least --min-dupes other tracks.
  2. For every track, compute the mean raw drum onset strength (all three
     bands, before z-scoring) from its feature file.
  3. Compare the collapsed group with the rest, and save a per-track table
     to results/drumless_check.csv so user can listen to a few of them.

If the collapsed tracks sit far below the median drum energy, the diagnosis
holds: they have (almost) no drums and the beat encoder maps them all to one point.
"""
import argparse
import numpy as np
import pandas as pd
from common.config import RESULTS_DIR, get_feature_path


def drum_energy(track_id):
    with np.load(get_feature_path(track_id)) as f:
        d = f["drum_features"].reshape(-1, 3)
    return d.mean(), d.max(axis=0).mean()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="")
    p.add_argument("--sim", type=float, default=0.99, help="cosine for 'near-identical'")
    p.add_argument("--min-dupes", type=int, default=3)
    args = p.parse_args()

    prefix = "beatflow" + (f"_{args.tag}" if args.tag else "")
    E = np.load(RESULTS_DIR / f"{prefix}_emb_beat.npy")
    meta = pd.read_csv(RESULTS_DIR / f"{prefix}_meta.csv")
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)

    S = E @ E.T
    np.fill_diagonal(S, -1)
    dupes = (S >= args.sim).sum(axis=1)
    meta["n_near_copies"] = dupes
    meta["collapsed"] = dupes >= args.min_dupes

    energy = [drum_energy(t) for t in meta["track_id"]]
    meta["drum_mean"] = [e[0] for e in energy]
    meta["drum_peak"] = [e[1] for e in energy]
    med = meta["drum_mean"].median()
    meta["drum_mean_vs_median"] = meta["drum_mean"] / med

    g = meta.groupby("collapsed")[["drum_mean_vs_median", "drum_peak"]].describe(percentiles=[0.5])
    print(f"collapsed tracks: {meta['collapsed'].sum()} of {len(meta)} "
          f"(cosine >= {args.sim} with >= {args.min_dupes} others)\n")
    print(g.round(3).to_string())
    low = meta["drum_mean_vs_median"] < 0.1
    print(f"\ntracks with drum energy < 10% of median: {low.sum()}, "
          f"of which collapsed: {(low & meta['collapsed']).sum()}")

    out = RESULTS_DIR / "drumless_check.csv"
    meta.sort_values(["collapsed", "drum_mean"], ascending=[False, True]).to_csv(out, index=False)
    print(f"\nper-track table: {out}")


if __name__ == "__main__":
    main()
