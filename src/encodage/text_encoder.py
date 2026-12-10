from functools import lru_cache
from sentence_transformers import SentenceTransformer
from configs.settings import settings

@lru_cache(maxsize=1)
def get_text_encoder() -> SentenceTransformer:
    return SentenceTransformer(settings.text_embedding_model)

def encode_texts(texts: list, batch_size: int = 32) -> list:
    model = get_text_encoder()
    vecs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return vecs.tolist()
