import json
import shutil
from dataclasses import asdict
from pathlib import Path
from loguru import logger

from configs.settings import settings
from src.ingestion.hashing import sha256_file, doc_id_from_hash
from src.ingestion.pdf_extractor import extract_pdf
from src.ingestion.dedupe import filter_decorative, hash_image

def ingest_document(pdf_path: Path) -> dict:
    # 1. Empreinte
    digest = sha256_file(pdf_path)
    doc_id = doc_id_from_hash(digest)

    # 2. Idempotence (EF-6)
    doc_dir = settings.data_processed / doc_id
    if doc_dir.exists():
        logger.info(f'Reingestion de {doc_id}, purge du dossier precedent')
        shutil.rmtree(doc_dir)
    doc_dir.mkdir(parents=True)

    # 3. Extraction
    extracted = extract_pdf(pdf_path)
    kept_images, stats = filter_decorative(extracted.image_blocks)

    # 4. Sauvegarde des images
    img_dir = settings.data_images / doc_id
    img_dir.mkdir(parents=True, exist_ok=True)
    images_meta = []
    for idx, img in enumerate(kept_images):
        img_id = f'{doc_id}_p{img.page}_i{idx}'
        fname = f'{img_id}.{img.ext}'
        (img_dir / fname).write_bytes(img.image_bytes)
        images_meta.append({
            'image_id': img_id,
            'page': img.page,
            'bbox': img.bbox,
            'width': img.width,
            'height': img.height,
            'path': str(img_dir / fname),
            'hash': hash_image(img),
            'decorative': False,
        })

    # 5. Sauvegarde des métadonnées
    text_blocks = [asdict(tb) for tb in extracted.text_blocks]
    meta = {
        'doc_id': doc_id,
        'sha256': digest,
        'source_name': pdf_path.name,
        'page_count': extracted.page_count,
        'extraction_method': extracted.extraction_method,
        'text_blocks': text_blocks,
        'images': images_meta,
        'image_stats': stats,
    }
    
    (doc_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    logger.success(f'{doc_id} : {len(text_blocks)} blocs texte, {len(images_meta)} images retenues')
    return meta

def ingest_batch(folder: Path) -> list:
    results, errors = [], []
    for pdf in sorted(folder.glob('*.pdf')):
        try:
            results.append(ingest_document(pdf))
        except Exception as e:
            logger.error(f'Echec sur {pdf.name} : {e}')
            errors.append({'file': pdf.name, 'error': str(e)})
    logger.info(f'Lot termine : {len(results)} succes, {len(errors)} echecs')
    return results