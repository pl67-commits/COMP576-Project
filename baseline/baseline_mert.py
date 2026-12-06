import numpy as np
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm
from transformers import AutoModel, Wav2Vec2FeatureExtractor

from common.config import (RESULTS_DIR, get_audio_path, l2_normalize,
                    list_available_track_ids)
from common.retriever import BaseRetriever

MERT_NAME = "m-a-p/MERT-v1-95M"
TARGET_SR = 24000
WINDOW_SEC = 30
HOP_SEC = 15


def load_model(device):
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        MERT_NAME, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MERT_NAME, trust_remote_code=True).to(device).eval()
    return processor, model

@torch.no_grad()
def extract_mert(audio_path, processor, model, device):
    wav, sr = torchaudio.load(str(audio_path))
    wav = wav.mean(0, keepdim=True)  # mono
    if sr != TARGET_SR:
        wav = torchaudio.functional.resample(wav, sr, TARGET_SR)
    wav = wav.squeeze(0).numpy()

    win = WINDOW_SEC * TARGET_SR
    hop = HOP_SEC * TARGET_SR
    if len(wav) <= win:
        chunks = [wav]
    else:
        chunks = [wav[i:i + win] for i in range(0, len(wav) - win + 1, hop)]

    embs = []
    for c in chunks:
        inputs = processor(c, sampling_rate=TARGET_SR,
                           return_tensors="pt").to(device)
        out = model(**inputs, output_hidden_states=True)
        embs.append(out.hidden_states[-1].mean(dim=1).squeeze(0).cpu().numpy())
    return np.mean(embs, axis=0).astype(np.float32)

def main():
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[device] {device}")

    # Load the model once, not per track.
    processor, model = load_model(device)

    ids = list_available_track_ids()
    embs, valid_ids = [], []
    for tid in tqdm(ids, desc="MERT embeddings"):
        p = get_audio_path(tid)
        if not p.exists():
            continue
        try:
            embs.append(extract_mert(p, processor, model, device))
            valid_ids.append(int(tid))
        except Exception as e:
            print(f"[skip] {tid}: {e}")

    assert len(valid_ids) > 0, "no embeddings extracted"

    E = l2_normalize(np.stack(embs))
    np.save(RESULTS_DIR / "mert_embeddings.npy", E)
    pd.DataFrame({"track_id": valid_ids}).to_csv(
        RESULTS_DIR / "mert_meta.csv", index=False)
    print(f"[done] corpus={len(valid_ids)}, dim={E.shape[1]}")

    retriever = BaseRetriever(E, valid_ids)
    for q in valid_ids[:5]:
        print(q, "->", retriever.topk(q, k=5))


if __name__ == "__main__":
    main()
