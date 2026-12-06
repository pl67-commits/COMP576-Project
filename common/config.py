import numpy as np
from pathlib import Path

DATA_ROOT = Path.home() / "Datasets" / "COMP576-FMA"
AUDIO_DIR = DATA_ROOT / "fma_small"
STEMS_DIR = DATA_ROOT / "stems"
FEATURES_DIR = DATA_ROOT / "features"
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

TRACKS_CSV = DATA_ROOT / "metadata" / "fma_metadata" / "tracks.csv"


def get_audio_path(track_id):
    s = f"{int(track_id):06d}"
    return AUDIO_DIR / s[:3] / f"{s}.mp3"

def get_stem_dir(track_id):
    return STEMS_DIR / "htdemucs" / f"{int(track_id):06d}"

def get_feature_path(track_id):
    return FEATURES_DIR / f"{int(track_id):06d}.npz"

def l2_normalize(X, eps=1e-8):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)

def list_available_track_ids():
    """Return track IDs that have a feature .npz file, so corpus is consistent."""
    ids = []
    for p in sorted(FEATURES_DIR.glob("*.npz")):
        try:
            ids.append(int(p.stem))
        except ValueError:
            continue
    return ids


if __name__ == "__main__":
    ids = list_available_track_ids()
    print(f"available tracks: {len(ids)}")
    if ids:
        print("first:", ids[0], get_feature_path(ids[0]))
