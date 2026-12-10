import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
from src.ingestion.pdf_extractor import extract_pdf

doc = extract_pdf(Path('data/raw/test_vraie_image.pdf'))
print(f'--- Resultats ---')
print(f'Pages : {doc.page_count}')
print(f'Blocs de texte : {len(doc.text_blocks)}')
print(f'Images extraites : {len(doc.image_blocks)}')
if doc.image_blocks:
    img = doc.image_blocks[0]
    print(f'-> Image 1 : page {img.page}, taille {img.width}x{img.height}, format {img.ext}')
