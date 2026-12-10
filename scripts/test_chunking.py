import sys, os, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
from src.normalisation.chunker import chunk_document
from configs.settings import settings

# On prend le premier document ingéré (celui avec 7 blocs texte)
doc_dir = list(settings.data_processed.iterdir())[0]
print(f'Dossier du document : {doc_dir.name}')

# Lire les métadonnées
meta = json.loads((doc_dir / 'meta.json').read_text(encoding='utf-8'))

# Découper
passages = chunk_document(meta)
print(f'Nombre de passages créés : {len(passages)}')

print('\n--- Apercu des passages ---')
for p in passages:
    print(f'[{p.passage_id}] (page {p.page}) : {p.text[:80]}...')
