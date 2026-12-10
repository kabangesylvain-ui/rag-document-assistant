import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.recherche.searcher import search_text_to_text, search_text_to_image

print("--- TEST 1 : Texte vers Texte ---")
hits = search_text_to_text("Document avec une vraie image", top_k=3)
for doc_id, score, payload in hits:
    # On recupere soit le texte du passage, soit le contexte de l'image
    contenu = payload.get("text", payload.get("context", "Aucun contenu"))
    print(f"Score : {score:.3f} | Mod : {payload.get('modality')} | Extrait : {contenu[:60]}...")

print("\n--- TEST 2 : Texte vers Image ---")
hits = search_text_to_image("un carre rouge sur fond blanc", top_k=3)
for img_id, score, payload in hits:
    contenu = payload.get("text", payload.get("context", "Aucun contenu"))
    print(f"Score : {score:.3f} | Mod : {payload.get('modality')} | Extrait : {contenu[:60]}...")