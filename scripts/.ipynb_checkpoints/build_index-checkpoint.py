import sys
import os
import json
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from loguru import logger
from configs.settings import settings
from src.ingestion.pipeline import ingest_batch
from src.normalisation.chunker import chunk_document
from src.normalisation.image_context import attach_contexts, compute_context_coverage
from src.encodage.text_encoder import encode_texts
from src.encodage.image_encoder import encode_image
from src.indexation.qdrant_store import create_collection, upsert_passages, upsert_images

# --- VLM integre directement ---
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from io import BytesIO
import torch

_vlm_processor = None
_vlm_model = None

def get_vlm():
    global _vlm_processor, _vlm_model
    if _vlm_processor is None or _vlm_model is None:
        print("Chargement du modele VLM (BLIP)...")
        _vlm_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _vlm_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return _vlm_processor, _vlm_model

def describe_image(image_bytes: bytes) -> str:
    processor, model = get_vlm()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    inputs = processor(img, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50)
    return processor.decode(out[0], skip_special_tokens=True)

def analyze_vqa(image_bytes: bytes) -> dict:
    """VQA simple utilisant le meme modele BLIP (sans charger un 2e modele)."""
    processor, model = get_vlm()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    
    questions = {
        "Quelle est la couleur principale ?": "What is the main color?",
        "Y a-t-il du texte dans l'image ?": "Is there text in the image?",
        "Quelle est la forme geometrique principale ?": "What is the main shape?",
    }
    results = {}
    for q_fr, q_en in questions.items():
        inputs = processor(img, q_en, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=20)
        results[q_fr] = processor.decode(out[0], skip_special_tokens=True)
    return results
# -------------------------------------------------------------------

def main():
    logger.info("1. Ingestion du corpus")
    docs = ingest_batch(settings.data_raw)

    all_passages = []
    all_images = []
    all_contexts = []

    logger.info("2. Normalisation et association image-contexte")
    for doc in docs:
        # Decoupage du texte
        passages = chunk_document(doc)
        for p in passages:
            p_dict = p.__dict__
            p_dict["source_name"] = doc["source_name"]
            all_passages.append(p_dict)

        # Association image-contexte
        all_text = " ".join(tb["text"] for tb in doc["text_blocks"])
        for img in doc["images"]:
            ctx = attach_contexts(img, doc["text_blocks"])
            all_contexts.append(ctx)

            img_enriched = dict(img)
            img_enriched["doc_id"] = doc["doc_id"]
            img_enriched["source_name"] = doc["source_name"]
            img_enriched["context"] = ctx.text
            img_enriched["context_type"] = ctx.attachment_type
            all_images.append(img_enriched)

    coverage = compute_context_coverage(all_contexts)
    logger.info(f"Couverture du contexte image : {coverage}")

    logger.info("3. Encodage du texte")
    text_vecs = encode_texts([p["text"] for p in all_passages])

    logger.info("4. Encodage des images (CLIP) et de leur contexte")
    if all_images:
        clip_vecs = [encode_image(Path(i["path"]).read_bytes()) for i in all_images]
        ctx_vecs = encode_texts([i["context"] or "image sans contexte" for i in all_images])
        
        # --- Generation des descriptions VLM ---
        logger.info("Generation des descriptions VLM...")
        for img in all_images:
            try:
                desc = describe_image(Path(img["path"]).read_bytes())
                img["vlm_description"] = desc
                logger.info(f"Image {img['image_id']} : {desc[:50]}...")
            except Exception as e:
                logger.warning(f"Echec VLM sur {img['image_id']} : {e}")
                img["vlm_description"] = ""

        # --- Analyse VQA (avec le meme modele) ---
        logger.info("Analyse VQA des images...")
        for img in all_images:
            try:
                analysis = analyze_vqa(Path(img["path"]).read_bytes())
                img["vqa_analysis"] = analysis
                logger.info(f"Image {img['image_id']} : {len(analysis)} questions posees")
            except Exception as e:
                logger.warning(f"Echec VQA sur {img['image_id']} : {e}")
                img["vqa_analysis"] = {}
    else:
        clip_vecs, ctx_vecs = [], []

    logger.info("5. Indexation dans Qdrant")
    create_collection(recreate=True)
    if all_passages:
        upsert_passages(all_passages, text_vecs)
    if all_images:
        upsert_images(all_images, clip_vecs, ctx_vecs)

    stats = {
        "documents": len(docs),
        "passages": len(all_passages),
        "images": len(all_images),
        "coverage": coverage
    }
    (settings.index_path / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.success(f"Indexation terminee avec succes ! Stats : {stats}")

if __name__ == "__main__":
    main()