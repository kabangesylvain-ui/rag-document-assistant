import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.recherche.searcher import search_text_to_text, search_text_to_image
from src.recherche.fusion import rrf_fuse
from src.restitution.answerer_local import generate_answer
from loguru import logger

# 1. Recherche
query = "Que montre le schema de test ?"
logger.info(f"Recherche pour : {query}")

hits_text = search_text_to_text(query, top_k=5)
hits_img = search_text_to_image(query, top_k=5)

# 2. Fusion RRF
rank_text = [h[0] for h in hits_text]
rank_img = [h[0] for h in hits_img]
fused_ranks = rrf_fuse([rank_text, rank_img])

# On reconstruit les payloads
all_payloads = {h[0]: h[2] for h in hits_text + hits_img}
candidates = [(cid, score, all_payloads[cid]) for cid, score in fused_ranks if cid in all_payloads]

logger.info(f"Fusion : {len(candidates)} candidats uniques")

# 3. Selection du contexte (on prend les 3 premiers)
selected = candidates[:3]

# 4. Generation de la reponse
logger.info("Generation de la reponse via SmolLM...")
answer = generate_answer(query, selected)

print("\n" + "="*50)
print("REPONSE FINALE DU SYSTEME :")
print("="*50)
print(answer.answer)
print("\nSOURCES TEXTE :")
for s in answer.text_sources:
    print(f" - {s.id} (page {s.page})")
print("\nSOURCES IMAGES :")
for s in answer.image_sources:
    print(f" - {s.id} (page {s.page})")