from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.recherche.searcher import search_text_to_text, search_text_to_image
from src.recherche.fusion import rrf_fuse

app = FastAPI(title="PFE-434 RAG Light")

class SearchQuery(BaseModel):
    query: str
    top_k: int = 5

@app.post("/search")
def search(q: SearchQuery):
    if not q.query.strip():
        raise HTTPException(422, "Query vide")
    
    hits_text = search_text_to_text(q.query, top_k=q.top_k)
    hits_img = search_text_to_image(q.query, top_k=q.top_k)
    
    rank_text = [h[0] for h in hits_text]
    rank_img = [h[0] for h in hits_img]
    fused = rrf_fuse([rank_text, rank_img])
    
    all_payloads = {h[0]: h[2] for h in hits_text + hits_img}
    candidates = [(cid, score, all_payloads[cid]) for cid, score in fused if cid in all_payloads]
    
    return {
        "query": q.query,
        "candidates": [{"id": c[0], "score": c[1], "payload": c[2]} for c in candidates[:5]]
    }