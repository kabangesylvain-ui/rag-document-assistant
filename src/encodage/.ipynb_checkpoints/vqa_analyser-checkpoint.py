import os
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "600"

from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
from io import BytesIO
import torch

_processor = None
_model = None

def get_vqa():
    global _processor, _model
    if _processor is None or _model is None:
        print("Chargement du modele VQA (BLIP-VQA)...")
        _processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
        _model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")
    return _processor, _model

def analyze_image(image_bytes: bytes, questions: list = None) -> dict:
    """Analyse l'image en repondant a des questions ciblees."""
    processor, model = get_vqa()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    
    if questions is None:
        questions = [
            "Quelle est la couleur principale ?",
            "Y a-t-il du texte dans l'image ?",
            "Quelle est la forme géométrique principale ?",
            "L'image est-elle un schéma, un graphique ou une photo ?"
        ]
    
    results = {}
    for q in questions:
        inputs = processor(img, q, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=20)
        results[q] = processor.decode(out[0], skip_special_tokens=True)
    
    return results