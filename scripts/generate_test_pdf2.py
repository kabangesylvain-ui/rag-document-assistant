import fitz
from PIL import Image, ImageDraw
from pathlib import Path

# 1. Créer une image de test avec Pillow
img = Image.new('RGB', (400, 300), color=(255, 255, 255))
draw = ImageDraw.Draw(img)
draw.rectangle([50, 50, 350, 250], outline='red', width=5)
draw.text((100, 120), 'CECI EST UNE VRAIE IMAGE', fill='black')
img_path = Path('data/raw/test_image.png')
img.save(img_path)

# 2. Créer un PDF et insérer l'image
doc = fitz.open()
page = doc.new_page()
page.insert_text((50, 50), 'Document avec une vraie image', fontsize=16)
page.insert_text((50, 80), 'Voici le schema ci-dessous :', fontsize=12)

# Insérer l'image
page.insert_image(fitz.Rect(50, 100, 300, 300), filename=str(img_path))

# Ajouter une légende
page.insert_text((50, 320), 'Figure 1 : Schema de test avec une image reelle.', fontsize=11)

doc.save('data/raw/test_vraie_image.pdf')
doc.close()
print('PDF avec vraie image genere !')
