import sys, os, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
from src.normalisation.image_context import attach_contexts, compute_context_coverage
from configs.settings import settings

# On reprend le document qui a une image (doc_c4a68...)
doc_dir = None
for d in settings.data_processed.iterdir():
    meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
    if len(meta['images']) > 0:
        doc_dir = d
        break

meta = json.loads((doc_dir / 'meta.json').read_text(encoding='utf-8'))
contexts = []

for img in meta['images']:
    ctx = attach_contexts(img, meta['text_blocks'])
    contexts.append(ctx)
    print(f'Image : {ctx.image_id}')
    print(f'Type de rattachement : {ctx.attachment_type}')
    print(f'Texte trouve : {ctx.text[:100]}...')
    print('---')

# Mesure de la couverture (EF-9)
stats = compute_context_coverage(contexts)
print(f'Couverture du contexte : {stats}')
