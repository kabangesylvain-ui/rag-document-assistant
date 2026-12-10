import uuid
from functools import lru_cache
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from configs.settings import settings

TEXT_DIM = 384
IMAGE_DIM = 512

# Fonction pour transformer une chaine en UUID valide
def make_uuid(s: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, s))

@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    url = settings.qdrant_url
    if url.startswith("http"):
        return QdrantClient(url=url, api_key=settings.qdrant_api_key)
    Path(url).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=url)

def create_collection(recreate: bool = False) -> None:
    client = get_client()
    exists = client.collection_exists(settings.qdrant_collection)
    if exists and recreate:
        client.delete_collection(settings.qdrant_collection)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config={
                "text": VectorParams(size=TEXT_DIM, distance=Distance.COSINE),
                "image": VectorParams(size=IMAGE_DIM, distance=Distance.COSINE),
            },
        )
        print("Collection creee avec succes !")

def upsert_passages(passages: list, vectors: list) -> None:
    client = get_client()
    points = []
    for p, v in zip(passages, vectors):
        points.append(PointStruct(
            id=make_uuid(p["passage_id"]),
            vector={"text": v},
            payload={
                "passage_id": p["passage_id"],
                "modality": "text",
                "doc_id": p["doc_id"],
                "page": p["page"],
                "text": p["text"],
                "section": p.get("section", "")
            }
        ))
    client.upsert(settings.qdrant_collection, points=points)
    print(f"{len(points)} passages inseres.")

def upsert_images(images: list, clip_vecs: list, ctx_vecs: list) -> None:
    client = get_client()
    points = []
    for img, cv, tv in zip(images, clip_vecs, ctx_vecs):
        points.append(PointStruct(
            id=make_uuid(img["image_id"]),
            vector={"image": cv, "text": tv},
            payload={
                "image_id": img["image_id"],
                "modality": "image",
                "doc_id": img["doc_id"],
                "page": img["page"],
                "path": img["path"],
                "context": img.get("context", ""),
                "context_type": img.get("context_type", "none"),
                "vlm_description": img.get("vlm_description", ""),
                "vqa_analysis": img.get("vqa_analysis", {})  # <-- AJOUT ICI
            }
        ))
    client.upsert(settings.qdrant_collection, points=points)
    print(f"{len(points)} images inseres.")