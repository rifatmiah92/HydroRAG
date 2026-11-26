"""
Generate authentic 384-dimensional dense embeddings for the 25 global disaster bulletins
using sentence-transformers (all-MiniLM-L6-v2).

Saves:
1. datasets/disaster_text_rag/disaster_bulletin_embeddings_minilm_384.npy
2. datasets/disaster_text_rag/disaster_query_embeddings_minilm_384.npy
3. datasets/disaster_text_rag/disaster_bulletin_embeddings_metadata.json
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_CSV = os.path.join(BASE_DIR, "datasets", "disaster_text_rag", "global_flood_disaster_bulletins.csv")
OUT_DIR = os.path.join(BASE_DIR, "datasets", "disaster_text_rag")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Domain-specific forecast-time queries for each basin
BASIN_QUERIES = {
    "ohio": "Severe riverine flooding, heavy storm precipitation, rapid stage crest, and reservoir inflow in Ohio River and Allegheny tributaries.",
    "colorado": "High-altitude spring snowmelt surge, rapid runoff, mountain tributary stage elevation, and flash flood cloudburst in Colorado River and Gunnison tributaries.",
    "rhine": "Winter rain-on-snow event, severe frontal deluge, navigability restrictions, and tributary flood wave along Upper Rhine River.",
    "brahmaputra": "Severe monsoonal depression, catastrophic delta inundation, multi-peak flood crest, and transboundary surge along Brahmaputra River.",
    "parana": "Subtropical convective convergence zone, heavy tropical deluge, El Nino storm track, and hydropower reservoir inflow in Upper Parana Basin.",
    "general": "Extreme riverine flood warning, heavy precipitation surge, bankfull crest, and rapid stage rise."
}

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print(f"GENERATING PRETRAINED DENSE EMBEDDINGS ({MODEL_NAME})")
    print("=" * 80)
    
    # 1. Load bulletins
    df = pd.read_csv(CORPUS_CSV)
    print(f"Loaded {len(df)} disaster bulletins from {CORPUS_CSV}")
    
    # 2. Load model
    print(f"Loading SentenceTransformer: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    
    # 3. Encode bulletins
    texts = df["summary_text"].tolist()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    embeddings = embeddings.astype(np.float32)
    print(f"Encoded bulletins matrix: {embeddings.shape} (dtype: {embeddings.dtype})")
    
    emb_path = os.path.join(OUT_DIR, "disaster_bulletin_embeddings_minilm_384.npy")
    np.save(emb_path, embeddings)
    emb_sha = sha256_file(emb_path)
    print(f"Saved bulletin embeddings: {emb_path} (SHA256: {emb_sha[:12]}...)")
    
    # 4. Encode forecast-time queries
    query_keys = list(BASIN_QUERIES.keys())
    query_texts = list(BASIN_QUERIES.values())
    query_embeddings = model.encode(query_texts, normalize_embeddings=True, show_progress_bar=False)
    query_embeddings = query_embeddings.astype(np.float32)
    
    query_dict = {}
    for i, k in enumerate(query_keys):
        query_dict[k] = query_embeddings[i].tolist()
        
    query_path = os.path.join(OUT_DIR, "disaster_query_embeddings_minilm_384.npy")
    np.save(query_path, query_embeddings)
    query_sha = sha256_file(query_path)
    print(f"Saved query embeddings: {query_path} (SHA256: {query_sha[:12]}...)")
    
    # 5. Metadata Catalog
    metadata = {
        "model_name": MODEL_NAME,
        "embedding_dimension": int(embeddings.shape[1]),
        "normalized": True,
        "similarity_metric": "cosine",
        "bulletin_count": len(df),
        "bulletin_embeddings_file": "disaster_bulletin_embeddings_minilm_384.npy",
        "bulletin_embeddings_sha256": emb_sha,
        "query_embeddings_file": "disaster_query_embeddings_minilm_384.npy",
        "query_embeddings_sha256": query_sha,
        "documents": []
    }
    
    for i, r in df.iterrows():
        metadata["documents"].append({
            "index": int(i),
            "id": str(r["id"]),
            "date": str(r["date"]),
            "region": str(r["region"]),
            "basin": str(r["basin"]),
            "text": str(r["summary_text"]),
            "text_sha256": hashlib.sha256(r["summary_text"].encode("utf-8")).hexdigest()
        })
        
    meta_path = os.path.join(OUT_DIR, "disaster_bulletin_embeddings_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata catalog: {meta_path}")

if __name__ == "__main__":
    main()
