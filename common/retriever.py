import numpy as np
from common.config import l2_normalize


class BaseRetriever:
    def __init__(self, embeddings, track_ids):
        assert len(embeddings) == len(track_ids)
        self.E = l2_normalize(np.asarray(embeddings, dtype=np.float32))
        self.track_ids = [int(t) for t in track_ids]
        self.id2idx = {tid: i for i, tid in enumerate(self.track_ids)}
        zero_rows = np.where(np.linalg.norm(self.E, axis=1) < 1e-6)[0]
        if len(zero_rows) > 0:
            print(f"[warn] {len(zero_rows)} zero embeddings will be excluded")

    def topk(self, query_id, k=10, exclude_self=True):
        query_id = int(query_id)
        if query_id not in self.id2idx:
            raise KeyError(f"query {query_id} not in corpus")
        q = self.E[self.id2idx[query_id]]
        sims = self.E @ q
        if exclude_self:
            sims[self.id2idx[query_id]] = -np.inf
        sims[np.linalg.norm(self.E, axis=1) < 1e-6] = -np.inf
        order = np.argsort(-sims)[:k]
        return [self.track_ids[i] for i in order]

    def score_matrix(self, query_ids, k=10):
        """Batch helper for evaluation: {query_id: [topk_ids]}"""
        return {int(q): self.topk(q, k) for q in query_ids}


if __name__ == "__main__":
    E = np.random.randn(10, 8).astype(np.float32)
    ids = list(range(100, 110))
    r = BaseRetriever(E, ids)
    assert len(r.topk(100, k=3)) == 3
    assert 100 not in r.topk(100, k=3)
    print("[ok] BaseRetriever self-test passed")
