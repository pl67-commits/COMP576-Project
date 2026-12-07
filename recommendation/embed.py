"""Embed every track with the trained encoders.

Run from the repo root:
    python -m recommendation.embed  (default: checkpoints/default/best.pt)
    python -m recommendation.embed --checkpoint checkpoints/no_orth/best.pt --tag no_orth

Writes to results/: beatflow[_tag]_emb_beat.npy, beatflow[_tag]_emb_flow.npy, beatflow[_tag]_meta.csv
"""
import argparse
import numpy as np
import pandas as pd
import torch
from common.config import RESULTS_DIR, list_available_track_ids
from training.dataset import load_tracks
from training.encoders import Encoder
from training.train import CHECKPOINT_DIR, get_device


def load_encoders(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    dim = ckpt["config"]["dim"]
    beat_enc, flow_enc = Encoder(3, dim).to(device), Encoder(2, dim).to(device)
    beat_enc.load_state_dict(ckpt["beat_state"])
    flow_enc.load_state_dict(ckpt["flow_state"])
    beat_enc.eval()   # BatchNorm must use its stored statistics
    flow_enc.eval()
    return beat_enc, flow_enc, ckpt

def make_embed_fn(checkpoint, branch="beat", device="cpu"):
    """Single-track embedder for evaluation/augment_eval.py.

    Returns embed_fn(drum_sync, vocal_sync) -> (dim,) unit vector for one branch,
    taking the (n_beats, 4, C) arrays produced by dataset.features.extract_features.
    """
    beat_enc, flow_enc, ckpt = load_encoders(checkpoint, device)
    enc, channels = (beat_enc, 3) if branch == "beat" else (flow_enc, 2)
    mean = ckpt["stats"][f"{branch}_mean"].numpy()
    std = ckpt["stats"][f"{branch}_std"].numpy()

    @torch.no_grad()
    def embed_fn(drum_sync, vocal_sync):
        x = drum_sync if branch == "beat" else vocal_sync
        x = (x.reshape(-1, channels).T - mean) / std
        return enc(torch.from_numpy(x[None].astype(np.float32)).to(device))[0].cpu().numpy()

    return embed_fn

@torch.no_grad()
def embed_corpus(checkpoint, device):
    beat_enc, flow_enc, ckpt = load_encoders(checkpoint, device)
    stats = {k: v.numpy() for k, v in ckpt["stats"].items()}
    ids, beats, flows = load_tracks(list_available_track_ids(), min_frames=8)

    emb_beat, emb_flow, has_vocals = [], [], []
    for beat, flow in zip(beats, flows):
        b = (beat - stats["beat_mean"]) / stats["beat_std"]
        f = (flow - stats["flow_mean"]) / stats["flow_std"]
        # Full track at once: global pooling accepts any length
        emb_beat.append(beat_enc(torch.from_numpy(b[None].astype(np.float32)).to(device))[0].cpu())
        vocals = bool(flow[1].mean() > ckpt["rms_threshold"])
        z_flow = flow_enc(torch.from_numpy(f[None].astype(np.float32)).to(device))[0].cpu()
        emb_flow.append(z_flow if vocals else torch.zeros_like(z_flow))   # instrumentals: no flow
        has_vocals.append(vocals)
    return ids, torch.stack(emb_beat).numpy(), torch.stack(emb_flow).numpy(), has_vocals

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "default" / "best.pt"))
    p.add_argument("--tag", default="", help="suffix for output files, e.g. no_orth")
    args = p.parse_args()

    ids, emb_beat, emb_flow, has_vocals = embed_corpus(args.checkpoint, get_device())
    prefix = "beatflow" + (f"_{args.tag}" if args.tag else "")
    np.save(RESULTS_DIR / f"{prefix}_emb_beat.npy", emb_beat)
    np.save(RESULTS_DIR / f"{prefix}_emb_flow.npy", emb_flow)
    pd.DataFrame({"track_id": ids, "has_vocals": has_vocals}).to_csv(
        RESULTS_DIR / f"{prefix}_meta.csv", index=False)
    print(f"embedded {len(ids)} tracks ({sum(has_vocals)} with vocals) -> {RESULTS_DIR}/{prefix}_*")


if __name__ == "__main__":
    main()
