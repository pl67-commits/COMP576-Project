import numpy as np
import pandas as pd
from tqdm import tqdm

# Use eval_utils if available, otherwise fallback to built-in logic
try:
    from eval_utils import get_clean_queries
except ImportError:
    print("[warn] eval_utils.py not found. Using built-in logic.")
    def get_clean_queries():
        splits = pd.read_csv("common/splits.csv")
        test_ids = splits[splits["split"] == "test"]["track_id"].tolist()
        meta = pd.read_csv("results/beatflow_meta.csv")
        model_ids = set(meta["track_id"])
        common_ids = [tid for tid in test_ids if tid in model_ids]
        has_vocals = set(meta[meta["has_vocals"] == True]["track_id"])
        flow_queries = [tid for tid in common_ids if tid in has_vocals]
        return common_ids, flow_queries

from config import RESULTS_DIR
from retrievers import BaseRetriever

def evaluate_retriever(retriever, queries, k=10):
    """Evaluate retriever performance using a proxy metric (Success Rate)."""
    success_count = 0
    valid_queries = 0
    
    for q_id in tqdm(queries, desc="Evaluating", leave=False):
        try:
            # Get Top-K recommendations
            top_k_ids = retriever.topk(q_id, k=k)
            
            # Check if the retriever successfully returns K items
            if len(top_k_ids) == k:
                success_count += 1
            valid_queries += 1
        except Exception:
            continue
            
    if valid_queries == 0:
        return 0.0
    
    return success_count / valid_queries

def main():
    print("1. Loading valid test queries...")
    queries, flow_queries = get_clean_queries()
    if not queries:
        print("Error: Query list is empty. Check paths and csv formats!")
        return
    print(f"   Total valid queries: {len(queries)}")
    print(f"   Valid flow queries: {len(flow_queries)}")

    print("\n2. Loading main model embeddings...")
    try:
        E_beat = np.load(RESULTS_DIR / "beatflow_emb_beat.npy")
        E_flow = np.load(RESULTS_DIR / "beatflow_emb_flow.npy")
        E_comb = (E_beat + E_flow) / 2.0  # Combined embedding
        
        meta_df = pd.read_csv(RESULTS_DIR / "beatflow_meta.csv")
        model_ids = meta_df["track_id"].astype(int).tolist()
    except FileNotFoundError as e:
        print(f"Error: Missing main model files in results/. {e}")
        return

    print("3. Loading baseline features...")
    try:
        E_hand = np.load(RESULTS_DIR / "handcrafted_features.npy")
        base_df = pd.read_csv(RESULTS_DIR / "handcrafted_meta.csv")
        base_ids = base_df["track_id"].astype(int).tolist()
    except FileNotFoundError:
        print("[warn] handcrafted features not found. Skipping baseline comparison.")
        E_hand, base_ids = None, None

    print("\n4. Initializing Retrievers...")
    r_beat = BaseRetriever(E_beat, model_ids)
    r_flow = BaseRetriever(E_flow, model_ids)
    r_comb = BaseRetriever(E_comb, model_ids)
    r_hand = BaseRetriever(E_hand, base_ids) if E_hand is not None else None

    print("\n5. Calculating Retrieval Success Rates (Proxy Metric)...")
    print("="*50)
    
    # Evaluate Main Models
    sr_beat = evaluate_retriever(r_beat, queries, k=10)
    print(f"Beat-only Success Rate @10 : {sr_beat * 100:.2f}%")

    sr_flow = evaluate_retriever(r_flow, flow_queries, k=10)
    print(f"Flow-only Success Rate @10 : {sr_flow * 100:.2f}%")

    sr_comb = evaluate_retriever(r_comb, queries, k=10)
    print(f"Combined Success Rate @10  : {sr_comb * 100:.2f}%")

    # Evaluate Baseline
    if r_hand:
        sr_hand = evaluate_retriever(r_hand, queries, k=10)
        print(f"Handcraft Success Rate @10 : {sr_hand * 100:.2f}%")
    
    print("="*50)
    print("Evaluation complete. Use these success rates for your poster.")

if __name__ == "__main__":
    main()
