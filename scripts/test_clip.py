import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from pathlib import Path
from src.encodage.image_encoder import encode_image, encode_text_for_clip

# On lit l'image de test qu'on a générée tout à l'heure
img_path = Path('data/raw/test_image.png')
img_bytes = img_path.read_bytes()

# 1. Encoder l'image
vec_img = encode_image(img_bytes)
print(f'Vecteur image : dimension {len(vec_img)}, 3 premieres valeurs : {[round(v, 3) for v in vec_img[:3]]}')

# 2. Encoder un texte avec CLIP (pour vérifier qu'ils sont dans le même espace)
vec_txt = encode_text_for_clip('un carre rouge sur fond blanc')
print(f'Vecteur texte : dimension {len(vec_txt)}, 3 premieres valeurs : {[round(v, 3) for v in vec_txt[:3]]}')

# 3. Calculer la similarité (produit scalaire, car les vecteurs sont normalisés)
import numpy as np
similarite = np.dot(vec_img, vec_txt)
print(f'Similarite texte-image : {similarite:.3f} (plus proche de 1 = meilleur)')
