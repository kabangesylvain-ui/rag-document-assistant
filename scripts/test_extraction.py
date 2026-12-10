import sys
import os

# Ajoute la racine du projet au chemin de recherche de Python
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pathlib import Path
from src.ingestion.pdf_extractor import extract_pdf

pdf_path = Path('data/raw/test_cdc.pdf')
doc = extract_pdf(pdf_path)

print(f'--- Resultats de l extraction ---')
print(f'Pages : {doc.page_count}')
print(f'Blocs de texte extraits : {len(doc.text_blocks)}')
print(f'Images extraites : {len(doc.image_blocks)}')
print('\n--- Apercu du texte ---')
for tb in doc.text_blocks[:5]:
    print(f'[Page {tb.page}] {tb.text[:60]}...')
