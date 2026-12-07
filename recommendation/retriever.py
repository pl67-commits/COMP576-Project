import argparse
import time
import numpy as np
import pandas as pd
from common.config import RESULTS_DIR, TRACKS_CSV, l2_normalize
from common.retriever import BaseRetriever


class BeatFlowRetriever(BaseRetriever):
    """S(A, B) = alpha * cos_beat(A, B) + (1 - alpha) * cos_flow(A, B)."""

    def __init__(self, emb_beat, emb_flow, track_ids, alpha=0.5):
        super().__init__(emb_beat, track_ids)   # sets self.E (beat) and the id maps
        self.E_flow = l2_normalize(np.asarray(emb_flow, dtype=np.float32))
        self.alpha = alpha

    @classmethod
    def from_results(cls, tag="", alpha=0.5):
        prefix = "beatflow" + (f"_{tag}" if tag else "")
        meta = pd.read_csv(RESULTS_DIR / f"{prefix}_meta.csv")
        return cls(np.load(RESULTS_DIR / f"{prefix}_emb_beat.npy"),
                   np.load(RESULTS_DIR / f"{prefix}_emb_flow.npy"),
                   meta["track_id"].tolist(), alpha=alpha)

    def topk(self, query_id, k=10, exclude_self=True):
        query_id = int(query_id)
        if query_id not in self.id2idx:
            raise KeyError(f"query {query_id} not in corpus")
        i = self.id2idx[query_id]
        alpha = self.alpha if np.any(self.E_flow[i]) else 1.0   # instrumental query: beat only
        sims = alpha * (self.E @ self.E[i]) + (1 - alpha) * (self.E_flow @ self.E_flow[i])
        if exclude_self:
            sims[i] = -np.inf
        order = np.argsort(-sims)[:k]
        return [self.track_ids[j] for j in order]

def describe(track_ids):
    """Artist and title from FMA metadata, if available."""
    if not TRACKS_CSV.exists():
        return {t: "" for t in track_ids}
    tracks = pd.read_csv(TRACKS_CSV, index_col=0, header=[0, 1])
    return {t: f"{tracks.loc[t, ('artist', 'name')]} - {tracks.loc[t, ('track', 'title')]}"
            if t in tracks.index else "" for t in track_ids}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("query", type=int, help="FMA track ID")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--alpha", type=float, default=0.5, help="beat weight in [0, 1]")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    start = time.perf_counter()
    retriever = BeatFlowRetriever.from_results(args.tag, args.alpha)
    results = retriever.topk(args.query, args.k)
    elapsed = time.perf_counter() - start

    names = describe([args.query] + results)
    print(f"query {args.query:06d} {names[args.query]}")
    for rank, tid in enumerate(results, 1):
        print(f"{rank:>3}. {tid:06d} {names[tid]}")
    print(f"({elapsed:.3f} s, alpha = {args.alpha})")


if __name__ == "__main__":
    main()
