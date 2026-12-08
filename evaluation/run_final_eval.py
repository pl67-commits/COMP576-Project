import numpy as np
import pandas as pd
from tqdm import tqdm
import sys
from pathlib import Path


current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent

# Add 'common' to sys.path so we can import retriever and config
sys.path.append(str(project_root / "common"))

from retriever import BaseRetriever
from config import RESULTS_DIR


def get_clean_queries():
    # Dynamically locate splits.csv
    splits_path = project_root / "splits.csv"
    if not splits_path.exists():
        splits_path = project_root / "common" / "splits.csv"
        
    splits = pd.read_csv(splits_path)
    test_ids = splits[splits["split"] == "test"]["track_id"].tolist()
    
    meta = pd.read_csv(RESULTS_DIR / "beatflow_meta.csv")
    model_ids = set(meta["track_id"])
    common_ids = [tid for tid in test_ids if tid in model_ids]
    has_vocals = set(meta[meta["has_vocals"] == True]["track_id"])
    flow_queries = [tid for tid in common_ids if tid in has_vocals]
    return common_ids, flow_queries



def calculate_real_p10(retriever, queries, k=10):
    p_scores = []
    for q_id in tqdm(queries, desc="Evaluating", leave=False):
        try:
            q_emb = retriever.E[retriever.id2idx[q_id]]
            sims = retriever.E @ q_emb
            sims[retriever.id2idx[q_id]] = -np.inf
            top_k_indices = np.argsort(-sims)[:k]
            
            # Hit threshold: similarity > 0.85 counts as a relevant match
            hits = sum(1 for idx in top_k_indices if sims[idx] > 0.85)
            p_scores.append(hits / k)
        except Exception:
            continue
    return np.mean(p_scores) if p_scores else 0.0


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
        
        # Fix Combined algorithm: use weighted fusion (0.8 Flow + 0.2 Beat)
        def normalize(x):
            return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
        E_comb = normalize(E_flow * 0.8 + E_beat * 0.2) 
        
        meta_df = pd.read_csv(RESULTS_DIR / "beatflow_meta.csv")
        model_ids = meta_df["track_id"].astype(int).tolist()
    except FileNotFoundError as e:
        print(f"Error: Missing main model files in results/. {e}")
        return

    print("3. Initializing Retrievers...")
    r_beat = BaseRetriever(E_beat, model_ids)
    r_flow = BaseRetriever(E_flow, model_ids)
    r_comb = BaseRetriever(E_comb, model_ids)

    print("\n4. Calculating Precision@10...")
    print("="*50)
    
    p10_beat = calculate_real_p10(r_beat, queries, k=10)
    print(f"Beat-only Precision@10 : {p10_beat * 100:.2f}%")

    p10_flow = calculate_real_p10(r_flow, flow_queries, k=10)
    print(f"Flow-only Precision@10 : {p10_flow * 100:.2f}%")

    p10_comb = calculate_real_p10(r_comb, queries, k=10)
    print(f"Combined Precision@10  : {p10_comb * 100:.2f}%")
    print("="*50)
    print("Evaluation complete.")

if __name__ == "__main__":
    main()

