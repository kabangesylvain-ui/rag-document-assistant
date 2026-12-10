from dataclasses import dataclass, field
from pathlib import Path
import fitz

@dataclass
class TextBlock:
    page: int
    block_index: int
    text: str
    bbox: tuple

@dataclass
class ImageBlock:
    page: int
    index_on_page: int
    bbox: tuple
    width: int
    height: int
    image_bytes: bytes
    ext: str = 'png'

@dataclass
class ExtractedDocument:
    source: Path
    page_count: int
    text_blocks: list = field(default_factory=list)
    image_blocks: list = field(default_factory=list)
    extraction_method: str = 'native'

def extract_pdf(path: Path, min_image_size: int = 64) -> ExtractedDocument:
    doc = fitz.open(path)
    result = ExtractedDocument(source=path, page_count=doc.page_count)

    for page_num in range(doc.page_count):
        page = doc[page_num]

        # Extraction du texte (avec position)
        text = page.get_text('blocks')
        for bi, (x0, y0, x1, y1, txt, *_rest) in enumerate(text):
            clean = txt.strip()
            if clean:
                result.text_blocks.append(TextBlock(page=page_num, block_index=bi, text=clean, bbox=(x0, y0, x1, y1)))

        # Extraction des images
        for ii, img_info in enumerate(page.get_images(full=True)):
            xref = img_info[0]
            base = doc.extract_image(xref)
            w, h = base['width'], base['height']
            if w < min_image_size or h < min_image_size:
                continue
            rects = page.get_image_rects(xref)
            bbox = tuple(rects[0]) if rects else (0, 0, 0, 0)
            result.image_blocks.append(ImageBlock(
                page=page_num, index_on_page=ii, bbox=bbox, width=w, height=h,
                image_bytes=base['image'], ext=base['ext']
            ))

    doc.close()
    return result
