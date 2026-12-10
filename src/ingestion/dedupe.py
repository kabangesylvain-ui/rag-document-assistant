import hashlib
from collections import Counter
from src.ingestion.pdf_extractor import ImageBlock

def hash_image(img: ImageBlock) -> str:
    return hashlib.sha256(img.image_bytes).hexdigest()

def filter_decorative(images: list, min_size: int = 100, repeat_threshold: int = 3) -> tuple:
    hashes = [hash_image(i) for i in images]
    counts = Counter(hashes)

    kept, rejected_small, rejected_repeat = [], 0, 0
    for img, h in zip(images, hashes):
        if img.width < min_size or img.height < min_size:
            rejected_small += 1
            continue
        if counts[h] >= repeat_threshold:
            rejected_repeat += 1
            continue
        kept.append(img)

    stats = {
        'total': len(images),
        'kept': len(kept),
        'rejected_small': rejected_small,
        'rejected_repeated': rejected_repeat,
    }
    return kept, stats
