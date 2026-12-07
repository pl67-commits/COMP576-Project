import numpy as np
import torch
from torch.utils.data import Dataset
from common.config import get_feature_path

BEAT_CHANNELS = 3   # low / mid / high drum onset strength
FLOW_CHANNELS = 2   # vocal onset strength, vocal RMS
RMS_CHANNEL = 1     # index of vocal RMS inside the flow array


def load_track(track_id):
    """Return (beat [3, T], flow [2, T]) as float32."""
    with np.load(get_feature_path(track_id)) as f:
        beat = f["drum_features"].reshape(-1, BEAT_CHANNELS).T
        flow = f["vocal_features"].reshape(-1, FLOW_CHANNELS).T
    T = min(beat.shape[1], flow.shape[1])
    return beat[:, :T].astype(np.float32), flow[:, :T].astype(np.float32)

def load_tracks(track_ids, min_frames=1):
    """Load several tracks, skipping missing files and tracks shorter than min_frames."""
    ids, beats, flows = [], [], []
    for tid in track_ids:
        try:
            beat, flow = load_track(tid)
        except FileNotFoundError:
            continue
        if beat.shape[1] < min_frames:
            continue
        ids.append(int(tid))
        beats.append(beat)
        flows.append(flow)
    return ids, beats, flows

def vocal_rms(flows):
    """Mean vocal RMS per track, used to flag instrumentals."""
    return np.array([f[RMS_CHANNEL].mean() for f in flows])

def channel_stats(arrays):
    """Per-channel mean and std over all frames of all arrays (train split only)."""
    frames = np.concatenate(arrays, axis=1)
    return frames.mean(axis=1, keepdims=True), frames.std(axis=1, keepdims=True) + 1e-6

def normalize(arrays, mean, std):
    return [((a - mean) / std).astype(np.float32) for a in arrays]

class ContrastiveDataset(Dataset):
    """Item i = two random views of track i: (beat_v1, beat_v2, flow_v1, flow_v2)."""

    def __init__(self, beats, flows, crop=64, augment=True, seed=7, min_gap=0):
        assert len(beats) == len(flows)
        self.beats, self.flows = beats, flows
        self.crop = crop
        self.min_gap = min_gap  # minimum distance between the two crop starts (0 = independent)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.beats)

    def _augment(self, x):
        if self.rng.random() < 0.5:                                   # ±1-frame jitter
            x = np.roll(x, self.rng.choice([-1, 1]), axis=1)
        x = x * self.rng.uniform(0.8, 1.2, size=(x.shape[0], 1))      # per-channel gain
        x = x + self.rng.normal(0.0, 0.05, size=x.shape)              # noise
        x[:, self.rng.random(x.shape[1]) < 0.1] = 0.0                 # time masking
        return x.astype(np.float32)

    def _starts(self, n_frames):
        """Two crop starts at least min_gap apart (or as far apart as the track allows)."""
        last = n_frames - self.crop
        if self.min_gap <= 0:
            return int(self.rng.integers(0, last + 1)), int(self.rng.integers(0, last + 1))
        starts = np.arange(last + 1)
        has_partner = starts[(starts <= last - self.min_gap) | (starts >= self.min_gap)]
        if len(has_partner) == 0:            # track too short: use the two ends
            return 0, last
        s1 = int(self.rng.choice(has_partner))
        s2 = int(self.rng.choice(starts[np.abs(starts - s1) >= self.min_gap]))
        return s1, s2

    def _view(self, i, start):
        beat, flow = self.beats[i], self.flows[i]   # same crop for both stems
        b = beat[:, start:start + self.crop].copy()
        f = flow[:, start:start + self.crop].copy()
        if self.augment:
            b, f = self._augment(b), self._augment(f)
        return torch.from_numpy(b), torch.from_numpy(f)

    def __getitem__(self, i):
        s1, s2 = self._starts(self.beats[i].shape[1])
        b1, f1 = self._view(i, s1)
        b2, f2 = self._view(i, s2)
        return b1, b2, f1, f2

def fixed_pairs(arrays, crop=64):
    """Deterministic validation pairs: first and last `crop` frames of each track."""
    x1 = torch.from_numpy(np.stack([a[:, :crop] for a in arrays]))
    x2 = torch.from_numpy(np.stack([a[:, -crop:] for a in arrays]))
    return x1, x2
