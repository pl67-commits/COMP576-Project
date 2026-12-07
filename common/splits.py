import numpy as np
import pandas as pd

from common.config import REPO_ROOT, list_available_track_ids

SPLITS_CSV = REPO_ROOT / "splits.csv"


def make_splits(track_ids, seed=7, fractions=(0.8, 0.1, 0.1)):
    """Shuffle track IDs with a fixed seed and assign train/val/test."""
    ids = np.array(sorted(int(t) for t in track_ids))
    np.random.default_rng(seed).shuffle(ids)
    n_train = int(round(fractions[0] * len(ids)))
    n_val = int(round(fractions[1] * len(ids)))
    split = ["train"] * n_train + ["val"] * n_val + ["test"] * (len(ids) - n_train - n_val)
    df = pd.DataFrame({"track_id": ids, "split": split}).sort_values("track_id")
    df.to_csv(SPLITS_CSV, index=False)
    return df

def load_splits(create_if_missing=True, seed=7):
    """Return {"train": [...], "val": [...], "test": [...]}."""
    if not SPLITS_CSV.exists():
        if not create_if_missing:
            raise FileNotFoundError(SPLITS_CSV)
        make_splits(list_available_track_ids(), seed=seed)
    df = pd.read_csv(SPLITS_CSV)
    return {s: df.loc[df["split"] == s, "track_id"].astype(int).tolist()
            for s in ("train", "val", "test")}


if __name__ == "__main__":
    splits = load_splits()
    print({k: len(v) for k, v in splits.items()}, "->", SPLITS_CSV)
