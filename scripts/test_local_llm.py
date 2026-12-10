import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.restitution.answerer_local import generate_answer
import time

fake_candidate = [("id_1", 0.9, {"modality": "text", "page": 1, "text": "Le chat est sur la table."})]

print("Test de generation avec TinyLlama (local)...")
start = time.time()
ans = generate_answer("Ou est le chat ?", fake_candidate)
end = time.time()

print(f"Temps de reponse : {end - start:.2f} secondes")
print("Reponse :", ans.answer)
