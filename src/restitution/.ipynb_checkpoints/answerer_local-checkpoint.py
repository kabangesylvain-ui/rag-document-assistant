import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"

from pydantic import BaseModel, Field
import torch
from transformers import pipeline

class Source(BaseModel):
    id: str
    page: int
    snippet: str
    vlm_description: str = ""
    vqa_analysis: dict = {}  # <-- AJOUT

class Answer(BaseModel):
    answer: str
    text_sources: list = Field(default_factory=list)
    image_sources: list = Field(default_factory=list)
    refused: bool = False

def build_context_block(selected):
    lines = []
    for cid, _score, payload in selected[:2]:
        if payload.get("modality") == "text":
            lines.append(f"Texte: {payload.get('text','')[:200]}")
        else:
            lines.append(f"Image: {payload.get('context','')[:100]}")
    return "\n".join(lines)

def generate_answer(query: str, selected) -> Answer:
    if not selected:
        return Answer(answer="Le corpus ne couvre pas cette question.", refused=True)

    # MODE DEGRADE : on prend le premier extrait de texte pertinent
    best_text = ""
    for cid, _score, payload in selected:
        if payload.get("modality") == "text":
            best_text = payload.get("text", "")
            break

    if not best_text:
        best_text = "Le corpus contient des informations, mais pas de texte pertinent."

    answer_text = f"Voici ce que j'ai trouvé : {best_text[:150]}..."

    text_sources, image_sources = [], []
    
    for cid, _, payload in selected:
        real_id = payload.get("passage_id") or payload.get("image_id") or str(cid)
        src = Source(
            id=str(real_id), 
            page=payload.get("page", 0), 
            snippet=(payload.get("text") or payload.get("context") or "")[:200],
            vlm_description=payload.get("vlm_description", ""),
            vqa_analysis=payload.get("vqa_analysis", {})  # <-- AJOUT
        )
        if payload.get("modality") == "image":
            image_sources.append(src)
        else:
            text_sources.append(src)

    return Answer(answer=answer_text, text_sources=text_sources, image_sources=image_sources, refused=False)