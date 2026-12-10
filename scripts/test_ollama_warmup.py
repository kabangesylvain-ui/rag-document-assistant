import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.restitution.answerer import generate_answer

# On simule un candidat tout simple
fake_candidate = [("id_1", 0.5, {"modality": "text", "page": 1, "text": "Ceci est un document de test."})]

print("Envoi de la requete a Ollama (patientez, le modele se charge...)")
ans = generate_answer("De quoi parle le document ?", fake_candidate)
print("Reponse :", ans.answer)
