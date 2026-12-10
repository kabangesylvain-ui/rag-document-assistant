from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_raw: Path = Path("./data/raw")
    data_processed: Path = Path("./data/processed")
    data_images: Path = Path("./data/images")
    index_path: Path = Path("./data/index")

    qdrant_url: str = "./data/index/qdrant"
    qdrant_collection: str = "ragmm_v1"
    
    text_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    top_k_text: int = 10
    top_k_image: int = 10
    api_token: str = "change-me-in-production"
    random_seed: int = 42

    def ensure_dirs(self) -> None:
        for p in (self.data_raw, self.data_processed, self.data_images, self.index_path):
            p.mkdir(parents=True, exist_ok=True)

settings = Settings()
settings.ensure_dirs()
