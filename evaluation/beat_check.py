import numpy as np
import pandas as pd
from tqdm import tqdm

from common.config import FEATURES_DIR, RESULTS_DIR


def beat_quality(npz_path):
    with np.load(npz_path) as f:
        beat_times = f["beat_times"].astype(np.float64)
        tempo = float(f["tempo_bpm"])

    intervals = np.diff(beat_times)
    if len(intervals) == 0:
        return dict(track_id=int(npz_path.stem), n_beats=0, tempo=tempo,
                    cv=np.nan, outlier_ratio=np.nan)

    med = float(np.median(intervals))
    return dict(
        track_id=int(npz_path.stem),
        n_beats=int(len(beat_times)),
        tempo=tempo,
        cv=float(intervals.std() / (intervals.mean() + 1e-8)),
        outlier_ratio=float((intervals > 2 * med).mean()),
    )

def main():
    rows = [beat_quality(p) for p in tqdm(
        sorted(FEATURES_DIR.glob("*.npz")), desc="Beat quality")]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "beat_quality.csv", index=False)

    n = len(df)
    print(f"total tracks: {n}")
    print(f"n_beats < 8        : {(df.n_beats < 8).sum()} "
          f"({(df.n_beats < 8).mean() * 100:.1f}%)")
    print(f"cv > 0.3           : {(df.cv > 0.3).sum()} "
          f"({(df.cv > 0.3).mean() * 100:.1f}%)")
    print(f"outlier_ratio > 0.1: {(df.outlier_ratio > 0.1).sum()} "
          f"({(df.outlier_ratio > 0.1).mean() * 100:.1f}%)")
    print(f"tempo range        : {df.tempo.min():.1f} - {df.tempo.max():.1f} BPM")


if __name__ == "__main__":
    main()
