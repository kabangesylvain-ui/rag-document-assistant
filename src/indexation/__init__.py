from functools import lru_cache
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, Range, VectorParams
from configs.settings import settings

TEXT_DIM = 384
IMAGE_DIM = 512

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
        for field in ("doc_id", "page", "modality", "lang", "image_id"):
            client.create_payload_index(settings.qdrant_collection, field, "keyword")
        client.create_payload_index(settings.qdrant_collection, "page", "integer")
        print("Collection creee avec succes !")