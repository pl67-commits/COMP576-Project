import torch
import torch.nn.functional as F


def _partner_index(n, device):
    """Row i's positive: i+n in the first half, i-n in the second."""
    return torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(device)

def nt_xent(z1, z2, tau=0.1):
    """NT-Xent: cross-entropy with computed logits and labels.

    logits[i, j] = cos(z_i, z_j) / tau; the "class" of crop i is its partner.
    """
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    logits = z @ z.T / tau
    self_mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, float("-inf"))   # a crop cannot pick itself
    return F.cross_entropy(logits, _partner_index(n, z.device))

def orthogonality_loss(z_beat, z_flow, eps=1e-6):
    """Mean squared cross-correlation between beat and flow dimensions."""
    zb = (z_beat - z_beat.mean(0)) / (z_beat.std(0) + eps)
    zf = (z_flow - z_flow.mean(0)) / (z_flow.std(0) + eps)
    c = zb.T @ zf / z_beat.shape[0]
    return (c ** 2).mean()

@torch.no_grad()
def top1_retrieval(z1, z2):
    """Fraction of crops whose nearest neighbor is their partner (accuracy)."""
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = z @ z.T
    sim.fill_diagonal_(float("-inf"))
    return (sim.argmax(dim=1) == _partner_index(n, z.device)).float().mean().item()

@torch.no_grad()
def embedding_std(z):
    """Mean per-dimension std across the batch; ~1/sqrt(dim) is healthy, ~0 means collapse."""
    return z.std(dim=0).mean().item()
