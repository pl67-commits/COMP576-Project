import math
import torch
from training.dataset import fixed_pairs
from training.encoders import Encoder
from training.losses import nt_xent
from training.train import get_device, parse_args, prepare_data, set_seed


def check_loss_scale(batch=128, dim=128, tau=0.1):
    z = torch.nn.functional.normalize(torch.randn(batch, dim), dim=1)
    w = torch.nn.functional.normalize(torch.randn(batch, dim), dim=1)
    random_loss = nt_xent(z, w, tau).item()
    identical_loss = nt_xent(z, z, tau).item()
    # log(2B-1), plus a small term because random cosines divided by tau are not exactly 0
    expected = math.log(2 * batch - 1) + 1 / (2 * dim * tau ** 2)
    print(f"[1] random views: {random_loss:.3f} (expected ≈ {expected:.3f}); "
          f"identical views: {identical_loss:.3f} (expected ≈ 0)")
    assert abs(random_loss - expected) < 0.5 and identical_loss < 0.2

def check_gradient_flow(data, device, crop):
    """Gradients reach every encoder and one step changes the weights."""
    beat_enc, flow_enc = Encoder(3).to(device), Encoder(2).to(device)
    params = list(beat_enc.parameters()) + list(flow_enc.parameters())
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.Adam(params, lr=1e-3)
    b1, b2 = fixed_pairs(data["train_beat"][:32], crop)
    f1, f2 = fixed_pairs(data["train_flow"][:32], crop)
    optimizer.zero_grad()
    loss = (nt_xent(beat_enc(b1.to(device)), beat_enc(b2.to(device)))
            + nt_xent(flow_enc(f1.to(device)), flow_enc(f2.to(device))))
    loss.backward()
    optimizer.step()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert any(not torch.equal(old, new) for old, new in zip(before, params))
    print(f"[2] gradient flow confirmed; one-batch loss {loss.item():.3f}")

def check_overfit(data, device, crop, n_tracks=16, steps=300):
    """Memorize 16 fixed pairs: if the loss doesn't fall well below its start, there's a bug."""
    for name, channels in (("beat", 3), ("flow", 2)):
        enc = Encoder(channels).to(device)
        optimizer = torch.optim.Adam(enc.parameters(), lr=1e-3)
        x1, x2 = fixed_pairs(data[f"train_{name}"][:n_tracks], crop)
        x1, x2 = x1.to(device), x2.to(device)
        start = None
        for _ in range(steps):
            optimizer.zero_grad()
            loss = nt_xent(enc(x1), enc(x2))
            loss.backward()
            optimizer.step()
            start = loss.item() if start is None else start
        print(f"[3] overfit {name}: loss {start:.3f} -> {loss.item():.3f}")
        assert loss.item() < 0.25 * start, f"{name} encoder failed to memorize {n_tracks} tracks"

def main():
    args = parse_args([])
    set_seed(args.seed)
    device = get_device()
    check_loss_scale()
    data = prepare_data(args)
    check_gradient_flow(data, device, args.crop)
    check_overfit(data, device, args.crop)
    print("all sanity checks passed")


if __name__ == "__main__":
    main()
