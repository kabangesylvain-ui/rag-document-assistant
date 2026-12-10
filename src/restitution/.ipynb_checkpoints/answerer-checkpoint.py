import httpx
from pydantic import BaseModel, Field
from configs.settings import settings

class Source(BaseModel):
    id: str
    page: int
    snippet: str

class Answer(BaseModel):
    answer: str
    text_sources: list = Field(default_factory=list)
    image_sources: list = Field(default_factory=list)
    refused: bool = False

SYSTEM_PROMPT = """Tu es un assistant documentaire. Reponds UNIQUEMENT a partir du contexte fourni.
Chaque affirmation doit citer [P:id] ou [I:id]. Si le contexte ne couvre pas la question, reponds
exactement : "Le corpus ne couvre pas cette question." N'invente aucune source."""

def build_context_block(selected):
    lines = []
    for cid, _score, payload in selected:
        if payload.get("modality") == "text":
            lines.append(f"[P:{cid}] (page {payload.get('page')}) {payload.get('text','')[:800]}")
        else:
            lines.append(f"[I:{cid}] (page {payload.get('page')}) contexte: {payload.get('context','')[:400]}")
    return "\n\n".join(lines)

def generate_answer(query: str, selected) -> Answer:
    if not selected:
        return Answer(answer="Le corpus ne couvre pas cette question.", refused=True)

    context = build_context_block(selected)
    prompt = f"Contexte:\n{context}\n\nQuestion: {query}\n\nReponse ancree :"

    try:
        resp = httpx.post(
            f"{settings.ollama_host}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "system": SYSTEM_PROMPT, "stream": False},
            timeout=120.0
        )
        resp.raise_for_status()
        text = resp.json()["response"].strip()
    except Exception as e:
        return Answer(answer=f"Erreur lors de la generation : {e}", refused=True)

    valid_ids = {cid for cid, _, _ in selected}
    text_sources, image_sources = [], []
    for cid, _, payload in selected:
        if cid not in valid_ids:
            continue
        src = Source(id=cid, page=payload.get("page", 0), snippet=(payload.get("text") or payload.get("context") or "")[:200])
        if payload.get("modality") == "image":
            image_sources.append(src)
        else:
            text_sources.append(src)

    refused = text.startswith("Le corpus ne couvre pas")
    return Answer(answer=text, text_sources=text_sources, image_sources=image_sources, refused=refused)