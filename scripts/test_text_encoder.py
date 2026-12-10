import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.encodage.text_encoder import encode_texts

texte = 'Ceci est un document de test.'
vecteur = encode_texts([texte])[0]

print(f'Texte : {texte}')
print(f'Dimension du vecteur : {len(vecteur)}')
print(f'Les 5 premieres valeurs : {[round(v, 4) for v in vecteur[:5]]}')
