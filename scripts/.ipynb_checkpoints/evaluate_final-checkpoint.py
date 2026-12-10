import sys
import os
import pandas as pd

sys.path.insert(0, os.path.abspath("."))

from src.recherche.searcher import search_text_to_text, search_text_to_image, search_image_to_image
from src.evaluation.metrics import recall_at_k, mrr, ndcg_at_k
from pathlib import Path

bench = {
    "text_to_text": [
        {"query": "Que montre le schema de test ?", "relevant_ids": ["doc_c4a68ca55d7c88ac_pass0000"]},
        {"query": "Document avec une vraie image", "relevant_ids": ["doc_c4a68ca55d7c88ac_pass0000"]}
    ],
    "text_to_image": [
        {"query": "un carre rouge sur fond blanc", "relevant_ids": ["doc_c4a68ca55d7c88ac_p0_i0"]}
    ],
    "image_to_image": [
        {"query": "test_image.png", "relevant_ids": ["doc_c4a68ca55d7c88ac_p0_i0"]}
    ]
}

def evaluate_regime(name, queries, search_fn, is_image=False):
    rows = []
    for q in queries:
        if is_image:
            img_path = Path("data/raw") / q["query"]
            if not img_path.exists():
                print(f"Image introuvable : {img_path}")
                continue
            hits = search_image_to_image(img_path.read_bytes(), top_k=10)
        else:
            hits = search_fn(q["query"], top_k=10)
            
        ranked = [str(h[0]) for h in hits]
        rel = set(q["relevant_ids"])
        
        rows.append({
            "recall@10": recall_at_k(ranked, rel, 10),
            "mrr": mrr(ranked, rel),
            "ndcg@10": ndcg_at_k(ranked, rel, 10),
        })
    
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    return {
        "Regime": name,
        "Requetes": len(df),
        "Recall@10": round(df["recall@10"].mean(), 3),
        "MRR": round(df["mrr"].mean(), 3),
        "nDCG@10": round(df["ndcg@10"].mean(), 3),
    }

results = []
print("Evaluation : Texte -> Texte")
res = evaluate_regime("Texte -> Texte", bench["text_to_text"], search_text_to_text)
if res: results.append(res)

print("Evaluation : Texte -> Image")
res = evaluate_regime("Texte -> Image", bench["text_to_image"], search_text_to_image)
if res: results.append(res)

print("Evaluation : Image -> Image")
res = evaluate_regime("Image -> Image", bench["image_to_image"], None, is_image=True)
if res: results.append(res)

print("\n" + "="*50)
print("TABLEAU DES RESULTATS")
print("="*50)
if results:
    df_final = pd.DataFrame(results)
    print(df_final.to_string(index=False))
else:
    print("Aucun resultat genere.")