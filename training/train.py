"""Train the beat and flow encoders.

Run from the repo root:
    python -m training.train    (read parser below for defaults)
    python -m training.train --lam 0 --run-name no_orth
"""
import argparse
import csv
import json
import numpy as np
import random
import torch
from common.config import REPO_ROOT
from common.splits import load_splits
from torch.utils.data import DataLoader
from training.dataset import (ContrastiveDataset, channel_stats, fixed_pairs,
                              load_tracks, normalize, vocal_rms)
from training.encoders import Encoder
from training.losses import embedding_std, nt_xent, orthogonality_loss, top1_retrieval

CHECKPOINT_DIR = REPO_ROOT / "checkpoints"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Contrastive training of beat/flow encoders")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--lam", type=float, default=0.0, help="orthogonality weight (0 disables)")
    p.add_argument("--crop", type=int, default=64, help="frames per crop (64 = 16 beats)")
    p.add_argument("--crop-gap", type=int, default=64,
                   help="minimum frames between the two crops' starts (64 = no overlap, 0 = independent)")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--vocal-threshold", type=float, default=0.1,
                   help="tracks with mean vocal RMS below this x the train median are instrumentals")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--run-name", default="default")
    return p.parse_args(argv)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def prepare_data(args):
    """Load train/val features, drop instrumentals, z-score with train statistics."""
    splits = load_splits(seed=args.seed)
    _, tr_beat, tr_flow = load_tracks(splits["train"], min_frames=args.crop)
    _, va_beat, va_flow = load_tracks(splits["val"], min_frames=args.crop)
    if not tr_beat or not va_beat:
        raise RuntimeError("No features found: check FEATURES_DIR in common/config.py")

    rms_threshold = float(args.vocal_threshold * np.median(vocal_rms(tr_flow)))
    keep_tr = vocal_rms(tr_flow) > rms_threshold
    keep_va = vocal_rms(va_flow) > rms_threshold
    tr_beat = [b for b, k in zip(tr_beat, keep_tr) if k]
    tr_flow = [f for f, k in zip(tr_flow, keep_tr) if k]
    va_beat = [b for b, k in zip(va_beat, keep_va) if k]
    va_flow = [f for f, k in zip(va_flow, keep_va) if k]
    print(f"train tracks: {len(tr_beat)} (dropped {int((~keep_tr).sum())} instrumentals), "
          f"val tracks: {len(va_beat)}")

    beat_mean, beat_std = channel_stats(tr_beat)
    flow_mean, flow_std = channel_stats(tr_flow)
    stats = {"beat_mean": beat_mean, "beat_std": beat_std,
             "flow_mean": flow_mean, "flow_std": flow_std}
    return {
        "train_beat": normalize(tr_beat, beat_mean, beat_std),
        "train_flow": normalize(tr_flow, flow_mean, flow_std),
        "val_beat": normalize(va_beat, beat_mean, beat_std),
        "val_flow": normalize(va_flow, flow_mean, flow_std),
        "stats": stats,
        "rms_threshold": rms_threshold,
    }

@torch.no_grad()
def evaluate(beat_enc, flow_enc, val_pairs, tau, device):
    """Validation: loss, top-1 segment retrieval, and collapse check, per branch."""
    beat_enc.eval()
    flow_enc.eval()
    out = {}
    for name, enc in (("beat", beat_enc), ("flow", flow_enc)):
        x1, x2 = val_pairs[name]
        z1, z2 = enc(x1.to(device)), enc(x2.to(device))
        out[f"{name}_loss"] = nt_xent(z1, z2, tau).item()
        out[f"{name}_top1"] = top1_retrieval(z1, z2)
        out[f"{name}_std"] = embedding_std(torch.cat([z1, z2]))
    beat_enc.train()
    flow_enc.train()
    return out

def save_checkpoint(path, beat_enc, flow_enc, data, args, epoch, metrics):
    torch.save({
        "beat_state": beat_enc.state_dict(),
        "flow_state": flow_enc.state_dict(),
        "stats": {k: torch.from_numpy(v) for k, v in data["stats"].items()},
        "rms_threshold": data["rms_threshold"],
        "config": vars(args),
        "epoch": epoch,
        "metrics": metrics,
    }, path)

def plot_loss(loss_history, path, window=50):
    """Plot loss, plus a moving average (contrastive loss can be noisy)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the loss plot")
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    steps = np.arange(1, len(loss_history) + 1)
    ax.plot(steps, loss_history, linewidth=0.8, alpha=0.4, label="per iteration")
    if len(loss_history) >= window:
        smooth = np.convolve(loss_history, np.ones(window) / window, mode="valid")
        ax.plot(steps[window - 1:], smooth, linewidth=1.5, label=f"moving average ({window})")
    ax.set(xlabel="Training iteration", ylabel="Total loss", title="Training loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device()
    run_dir = CHECKPOINT_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"PyTorch {torch.__version__}; using {device}; saving to {run_dir}")

    # 1) Data
    data = prepare_data(args)
    dataset = ContrastiveDataset(data["train_beat"], data["train_flow"], crop=args.crop, seed=args.seed,
                                 min_gap=args.crop_gap)
    loader = DataLoader(dataset, batch_size=min(args.batch_size, len(dataset)), shuffle=True,
                        drop_last=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    val_pairs = {"beat": fixed_pairs(data["val_beat"], args.crop),
                 "flow": fixed_pairs(data["val_flow"], args.crop)}

    # 2) Model: two encoders, one optimizer over both
    beat_enc = Encoder(3, args.dim).to(device)
    flow_enc = Encoder(2, args.dim).to(device)
    params = list(beat_enc.parameters()) + list(flow_enc.parameters())
    optimizer = torch.optim.Adam(params, lr=args.lr)
    print(f"parameters per encoder: {sum(p.numel() for p in beat_enc.parameters()):,}")

    # 3) Training
    loss_history, eval_rows = [], []
    best = (-1.0, float("inf")) # (mean val top-1, mean val loss): higher top-1, then lower loss
    for epoch in range(1, args.epochs + 1):
        beat_enc.train()
        flow_enc.train()
        running = 0.0
        for b1, b2, f1, f2 in loader:
            b1, b2, f1, f2 = (t.to(device) for t in (b1, b2, f1, f2))
            optimizer.zero_grad()
            zb1, zb2 = beat_enc(b1), beat_enc(b2)
            zf1, zf2 = flow_enc(f1), flow_enc(f2)
            loss = nt_xent(zb1, zb2, args.tau) + nt_xent(zf1, zf2, args.tau)
            if args.lam > 0:
                loss = loss + args.lam * orthogonality_loss(zb1, zf1)
            loss.backward()
            optimizer.step()
            loss_history.append(loss.item())
            running += loss.item()

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(beat_enc, flow_enc, val_pairs, args.tau, device)
            metrics.update(epoch=epoch, train_loss=running / len(loader))
            eval_rows.append(metrics)
            print(f"Epoch [{epoch}/{args.epochs}] train loss {metrics['train_loss']:.4f} | "
                  f"val top-1 beat {metrics['beat_top1']:.3f} flow {metrics['flow_top1']:.3f} | "
                  f"std beat {metrics['beat_std']:.3f} flow {metrics['flow_std']:.3f}")
            score = ((metrics["beat_top1"] + metrics["flow_top1"]) / 2,
                     (metrics["beat_loss"] + metrics["flow_loss"]) / 2)
            if score[0] > best[0] or (score[0] == best[0] and score[1] < best[1]):
                best, best_metrics = score, metrics
                save_checkpoint(run_dir / "best.pt", beat_enc, flow_enc, data, args, epoch, metrics)

    save_checkpoint(run_dir / "last.pt", beat_enc, flow_enc, data, args, args.epochs, eval_rows[-1])
    with open(run_dir / "loss_history.csv", "w", newline="") as f:
        csv.writer(f).writerows([["iteration", "loss"]] + list(enumerate(loss_history, 1)))
    with open(run_dir / "eval_history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(eval_rows[0]))
        writer.writeheader()
        writer.writerows(eval_rows)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    plot_loss(loss_history, run_dir / "loss.png")
    print(f"best mean val top-1: {best[0]:.3f} -> {run_dir / 'best.pt'}")
    return best_metrics


if __name__ == "__main__":
    main()
