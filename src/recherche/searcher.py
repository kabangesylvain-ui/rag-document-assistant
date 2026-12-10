import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from qdrant_client.models import NamedVector
from configs.settings import settings
from src.encodage.text_encoder import encode_texts
from src.encodage.image_encoder import encode_text_for_clip, encode_image
from src.indexation.qdrant_store import get_client

def search_text_to_text(query: str, top_k: int = 5):
    """Regime 1 : chercher des passages de texte a partir d'une question."""
    vec = encode_texts([query])[0]
    hits = get_client().search(
        collection_name=settings.qdrant_collection,
        query_vector=NamedVector(name="text", vector=vec),
        limit=top_k,
        with_payload=True
    )
    return [(h.payload.get("passage_id"), h.score, h.payload) for h in hits]

def search_text_to_image(query: str, top_k: int = 5):
    """Regime 2 : chercher des images a partir d'une description textuelle."""
    vec = encode_text_for_clip(query)
    hits = get_client().search(
        collection_name=settings.qdrant_collection,
        query_vector=NamedVector(name="image", vector=vec),
        limit=top_k,
        with_payload=True
    )
    return [(h.payload.get("image_id"), h.score, h.payload) for h in hits]

def search_image_to_image(image_bytes: bytes, top_k: int = 5):
    """Regime 3 : chercher des images similaires a partir d'une image."""
    vec = encode_image(image_bytes)
    hits = get_client().search(
        collection_name=settings.qdrant_collection,
        query_vector=NamedVector(name="image", vector=vec),
        limit=top_k,
        with_payload=True
    )
    return [(h.payload.get("image_id"), h.score, h.payload) for h in hits]