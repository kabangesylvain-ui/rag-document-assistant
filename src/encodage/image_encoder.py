from functools import lru_cache
from io import BytesIO
import open_clip
import torch
from PIL import Image
from configs.settings import settings

@lru_cache(maxsize=1)
def get_clip():
    model, _, preprocess = open_clip.create_model_and_transforms(
        settings.clip_model, pretrained=settings.clip_pretrained
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(settings.clip_model)
    return model, preprocess, tokenizer

@torch.no_grad()
def encode_image(image_bytes: bytes) -> list:
    model, preprocess, _ = get_clip()
    img = Image.open(BytesIO(image_bytes)).convert('RGB')
    tensor = preprocess(img).unsqueeze(0)
    vec = model.encode_image(tensor)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.squeeze(0).tolist()

@torch.no_grad()
def encode_text_for_clip(text: str) -> list:
    model, _, tokenizer = get_clip()
    tokens = tokenizer([text])
    vec = model.encode_text(tokens)
    vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.squeeze(0).tolist()
