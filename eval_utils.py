import pandas as pd

def get_clean_queries():
   
    splits = pd.read_csv("common/splits.csv")
    test_ids = splits[splits["split"] == "test"]["track_id"].tolist()
    
   
    meta = pd.read_csv("results/beatflow_meta.csv")
    model_ids = set(meta["track_id"])
    has_vocals = set(meta[meta["has_vocals"] == True]["track_id"])
    
    
   
    baseline = pd.read_csv("results/handcrafted_meta.csv")
    baseline_ids = set(baseline["track_id"])
    
    
    common_ids = model_ids.intersection(baseline_ids)
    
  
    valid_queries = [tid for tid in test_ids if tid in common_ids]
    valid_flow_queries = [tid for tid in valid_queries if tid in has_vocals]
    
    return valid_queries, valid_flow_queries
