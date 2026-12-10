import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"

from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from io import BytesIO
import torch

_processor = None
_model = None

def get_blip():
    global _processor, _model
    if _processor is None or _model is None:
        print("Chargement du modele VLM (BLIP)...")
        _processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return _processor, _model

def describe_image(image_bytes: bytes) -> str:
    """Genere une description textuelle de l'image via un modele Vision-Langage."""
    processor, model = get_blip()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    
    inputs = processor(img, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50)
    
    description = processor.decode(out[0], skip_special_tokens=True)
    return description