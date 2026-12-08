import librosa
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from common.config import DATA_ROOT, FEATURES_DIR, RESULTS_DIR, get_stem_dir
from dataset.features import extract_features, track_beats  # from your notebook

AUG_DIR = DATA_ROOT / "augmented_stems"
AUG_DIR.mkdir(exist_ok=True)


def make_variants(track_id, seed=42):
    """Return {variant_name: (drums, vocals)} for invariance/sensitivity tests."""
    stem_dir = get_stem_dir(track_id)
    drums, sr = librosa.load(stem_dir / "drums.wav", sr=None, mono=True)
    vocals, _ = librosa.load(stem_dir / "vocals.wav", sr=sr, mono=True)

    variants = {
        # Invariance: tempo, key, timbre changes should barely alter embeddings.
        "time_stretch_0.9": (
            librosa.effects.time_stretch(drums, rate=0.9),
            librosa.effects.time_stretch(vocals, rate=0.9)),
        "time_stretch_1.1": (
            librosa.effects.time_stretch(drums, rate=1.1),
            librosa.effects.time_stretch(vocals, rate=1.1)),
        "pitch_shift_+2": (
            librosa.effects.pitch_shift(drums, sr=sr, n_steps=2),
            librosa.effects.pitch_shift(vocals, sr=sr, n_steps=2)),
        # Sensitivity: shifting drum onsets should change the beat embedding.
        "drum_shift": (np.roll(drums, sr // 4), vocals),
    }
    return variants, sr

def features_from_arrays(drums, vocals, sr):
    _, beat_times = track_beats(drums, sr)
    drum_sync, vocal_sync = extract_features(drums, vocals, sr, beat_times)
    return drum_sync, vocal_sync

def main(embed_fn=None, n_tracks=30, seed=42):
    """embed_fn: (drum_sync, vocal_sync) -> (d,) L2-normalized model embedding.
    If None, a band-mean placeholder is used so the pipeline runs end-to-end."""
    if embed_fn is None:
        def embed_fn(d, v):
            return np.concatenate([d.mean(axis=(0, 1)), v.mean(axis=(0, 1))])
        print("[warn] using placeholder embed_fn; replace with model encoder")

    rng = np.random.default_rng(seed)
    all_ids = [int(p.stem) for p in sorted(FEATURES_DIR.glob("*.npz"))]
    ids = list(rng.choice(all_ids, size=min(n_tracks, len(all_ids)),
                          replace=False))

    rows = []
    for tid in tqdm(ids, desc="Augment eval"):
        try:
            variants, sr = make_variants(tid, seed=seed)
        except Exception as e:
            print(f"[skip] {tid}: {e}")
            continue

        with np.load(FEATURES_DIR / f"{tid:06d}.npz") as f:
            base = embed_fn(f["drum_features"], f["vocal_features"])
        base = base / (np.linalg.norm(base) + 1e-8)

        for name, (d, v) in variants.items():
            try:
                ds, vs = features_from_arrays(d, v, sr)
                e = embed_fn(ds, vs)
                e = e / (np.linalg.norm(e) + 1e-8)
                rows.append({"track_id": tid, "variant": name,
                             "cos": float(base @ e)})
            except Exception as err:
                rows.append({"track_id": tid, "variant": name,
                             "cos": np.nan, "err": str(err)})

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "augment_eval.csv", index=False)
    print(df.groupby("variant")["cos"].agg(["mean", "std", "count"]))


if __name__ == "__main__":
    import sys
    sys.path.append("recommendation") 
    from recommendation.embed import make_embed_fn
    
    checkpoint = "checkpoints/default/best.pt"
    
    
    print("Running Augment Eval for Beat Branch...")
    beat_fn = make_embed_fn(checkpoint, branch="beat")
    main(embed_fn=beat_fn, n_tracks=30)
    
    print("Running Augment Eval for Flow Branch...")
    flow_fn = make_embed_fn(checkpoint, branch="flow")
    main(embed_fn=flow_fn, n_tracks=30)
