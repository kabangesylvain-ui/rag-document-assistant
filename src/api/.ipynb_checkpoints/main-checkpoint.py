from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.recherche.searcher import search_text_to_text, search_text_to_image, search_image_to_image
from src.recherche.fusion import rrf_fuse
from src.restitution.answerer_local import generate_answer
from configs.settings import settings

app = FastAPI(title="PFE-434 RAG Multimodal")

class SearchQuery(BaseModel):
    query: str
    top_k: int = 5
    filter_doc: str | None = None
    filter_modality: str | None = None
    filter_page_min: int | None = None
    filter_page_max: int | None = None

@app.post("/search")
def search(q: SearchQuery):
    if not q.query.strip():
        raise HTTPException(422, "Query vide")
    
    hits_text = search_text_to_text(q.query, top_k=q.top_k * 2)
    hits_img = search_text_to_image(q.query, top_k=q.top_k * 2)
    
    def apply_filters(hits, modality_name):
        filtered = []
        for cid, score, payload in hits:
            if q.filter_doc and payload.get("doc_id") != q.filter_doc: continue
            if q.filter_modality and q.filter_modality.lower() != modality_name: continue
            if q.filter_page_min is not None and payload.get("page", 0) < q.filter_page_min: continue
            if q.filter_page_max is not None and payload.get("page", 0) > q.filter_page_max: continue
            filtered.append((cid, score, payload))
        return filtered
    
    hits_text = apply_filters(hits_text, "texte")
    hits_img = apply_filters(hits_img, "image")
    
    rank_text = [h[0] for h in hits_text]
    rank_img = [h[0] for h in hits_img]
    fused = rrf_fuse([rank_text, rank_img])
    
    all_payloads = {h[0]: h[2] for h in hits_text + hits_img}
    candidates = [(cid, score, all_payloads[cid]) for cid, score in fused if cid in all_payloads]
    selected = candidates[:3]
    
    seen_ids = set()
    deduped = []
    for cid, score, payload in selected:
        real_id = payload.get("passage_id") or payload.get("image_id") or str(cid)
        if real_id not in seen_ids:
            seen_ids.add(real_id)
            deduped.append((cid, score, payload))
    selected = deduped
    
    answer_obj = generate_answer(q.query, selected)
    
    text_sources_with_score = []
    image_sources_with_score = []
    
    for cid, score, payload in selected:
        real_id = payload.get("passage_id") or payload.get("image_id") or str(cid)
        for src in answer_obj.text_sources + answer_obj.image_sources:
            if src.id == real_id:
                src_dict = src.model_dump()
                src_dict["score"] = round(float(score), 3)
                src_dict["source_name"] = payload.get("source_name", "") # <-- AJOUT
                if payload.get("modality") == "image":
                    image_sources_with_score.append(src_dict)
                else:
                    text_sources_with_score.append(src_dict)
    
    return {
        "answer": answer_obj.answer,
        "text_sources": text_sources_with_score,
        "image_sources": image_sources_with_score
    }

@app.post("/search/image")
async def search_by_image(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(413, "Image trop volumineuse")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(415, "Format non pris en charge")
    
    hits = search_image_to_image(data, top_k=5)
    return {"hits": [{"id": i, "score": s, "payload": p} for i, s, p in hits]}

@app.get("/image/{image_id}")
def get_image(image_id: str):
    from src.indexation.qdrant_store import get_client
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    
    client = get_client()
    try:
        points, _ = client.scroll(
            collection_name=settings.qdrant_collection,
            scroll_filter=Filter(must=[FieldCondition(key="image_id", match=MatchValue(value=image_id))]),
            limit=1
        )
        if not points:
            raise HTTPException(404, "Image non trouvée")
        
        path = Path(points[0].payload["path"])
        if not path.exists():
            raise HTTPException(404, "Fichier image introuvable")
        
        return FileResponse(path)
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/document/{doc_id}")
def get_document(doc_id: str):
    from src.ingestion.hashing import sha256_file, doc_id_from_hash
    raw_dir = settings.data_raw
    for pdf in raw_dir.glob("*.pdf"):
        if doc_id_from_hash(sha256_file(pdf)) == doc_id:
            return FileResponse(pdf)
    raise HTTPException(404, "Document introuvable")