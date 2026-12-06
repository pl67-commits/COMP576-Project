import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from common.config import (RESULTS_DIR, get_feature_path, l2_normalize,
                    list_available_track_ids)
from common.retriever import BaseRetriever


def extract_handcrafted(npz_path):
    """Extract a fixed-length rhythm descriptor from one feature file."""
    with np.load(npz_path) as f:
        tempo = float(f["tempo_bpm"])
        beat_times = f["beat_times"].astype(np.float64)
        drum = f["drum_features"].astype(np.float32)    # (n_beats, 4, 3)
        vocal = f["vocal_features"].astype(np.float32)  # (n_beats, 4, 2)

    drum_band = drum.mean(axis=(0, 1))              # (3,)
    band_sum = float(drum_band.sum()) + 1e-8
    intervals = np.diff(beat_times) if len(beat_times) > 1 else np.array([1.0])

    feat = np.array([
        tempo,
        float(drum.sum(axis=-1).mean()),                          # drum onset rate
        float(drum_band[0] / band_sum),                           # low-band ratio
        float(drum_band[1] / band_sum),                           # mid-band ratio
        float(drum_band[2] / band_sum),                           # high-band ratio
        float(vocal[..., 0].mean()),                              # vocal onset rate
        float(vocal[..., 1].mean()),                              # vocal energy mean
        float(vocal[..., 1].std()),                               # vocal energy std
        float((vocal[..., 0] > np.median(vocal[..., 0])).mean()), # syllable rate proxy
        float(intervals.std() / (intervals.mean() + 1e-8)),       # beat interval CV
    ], dtype=np.float32)
    return feat

def build_handcrafted_corpus(track_ids=None):
    if track_ids is None:
        track_ids = list_available_track_ids()

    feats, valid_ids = [], []
    for tid in tqdm(track_ids, desc="Handcrafted features"):
        p = get_feature_path(tid)
        if not p.exists():
            continue
        try:
            feats.append(extract_handcrafted(p))
            valid_ids.append(int(tid))
        except Exception as e:
            print(f"[skip] {tid}: {e}")

    assert len(valid_ids) > 0, "no features extracted"

    X = np.stack(feats)
    scaler = StandardScaler().fit(X)
    X_norm = l2_normalize(scaler.transform(X).astype(np.float32))
    return X_norm, valid_ids, scaler

def main():
    X, ids, scaler = build_handcrafted_corpus()
    assert len(ids) == X.shape[0] and len(ids) > 0

    np.save(RESULTS_DIR / "handcrafted_features.npy", X)
    pd.DataFrame({"track_id": ids}).to_csv(
        RESULTS_DIR / "handcrafted_meta.csv", index=False)
    joblib.dump(scaler, RESULTS_DIR / "handcrafted_scaler.joblib")
    print(f"[done] corpus={len(ids)}, dim={X.shape[1]}")

    retriever = BaseRetriever(X, ids)
    for q in ids[:5]:
        print(q, "->", retriever.topk(q, k=5))


if __name__ == "__main__":
    main()
