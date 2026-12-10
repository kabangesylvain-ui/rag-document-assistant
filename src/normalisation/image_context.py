import re
from dataclasses import dataclass
from src.ingestion.pdf_extractor import TextBlock

CAPTION_RE = re.compile(r'^(figure|fig\.?|tableau|table|schéma|diagramme)\s*\d+', re.IGNORECASE)
REFERENCE_RE = re.compile(r'(voir\s+(figure|fig\.?)|cf\.?\s+(figure|fig\.?))\s*(\d+)', re.IGNORECASE)

@dataclass
class ImageContext:
    image_id: str
    attachment_type: str  # caption | neighbor | reference | none
    text: str

def find_caption(image_bbox, text_blocks: list, page: int, max_distance: float = 120.0):
    best, best_d = None, max_distance
    img_x0, img_y0, img_x1, img_y1 = image_bbox
    for tb in text_blocks:
        if tb['page'] != page:
            continue
        if not CAPTION_RE.match(tb['text']):
            continue
        d = abs(tb['bbox'][1] - img_y1) if tb['bbox'][1] > img_y0 else abs(img_y0 - tb['bbox'][3])
        if d < best_d:
            best, best_d = tb, d
    return best

def find_neighbor(image_bbox, text_blocks: list, page: int):
    img_x0, img_y0, img_x1, img_y1 = image_bbox
    img_cx, img_cy = (img_x0 + img_x1) / 2, (img_y0 + img_y1) / 2
    best, best_d = None, float('inf')
    for tb in text_blocks:
        if tb['page'] != page or len(tb['text']) < 20:
            continue
        cx, cy = (tb['bbox'][0] + tb['bbox'][2]) / 2, (tb['bbox'][1] + tb['bbox'][3]) / 2
        d = ((cx - img_cx) ** 2 + (cy - img_cy) ** 2) ** 0.5
        if d < best_d:
            best, best_d = tb, d
    return best

def attach_contexts(image_meta: dict, text_blocks: list) -> ImageContext:
    image_id = image_meta['image_id']
    
    # 1. Chercher une légende
    cap = find_caption(image_meta['bbox'], text_blocks, image_meta['page'])
    if cap:
        return ImageContext(image_id=image_id, attachment_type='caption', text=cap['text'])

    # 2. Chercher le voisin le plus proche
    neigh = find_neighbor(image_meta['bbox'], text_blocks, image_meta['page'])
    if neigh:
        return ImageContext(image_id=image_id, attachment_type='neighbor', text=neigh['text'])

    return ImageContext(image_id=image_id, attachment_type='none', text='')

def compute_context_coverage(contexts: list) -> dict:
    total = len(contexts)
    without = sum(1 for c in contexts if c.attachment_type == 'none')
    return {
        'total': total,
        'with_context': total - without,
        'without_context': without,
        'coverage': (total - without) / total if total else 0.0
    }
