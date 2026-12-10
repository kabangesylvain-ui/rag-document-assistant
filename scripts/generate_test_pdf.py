import fitz

doc = fitz.open()

# Page 1
page = doc.new_page()
page.insert_text((50, 50), 'Manuel Technique - Test', fontsize=20)
page.insert_text((50, 100), '1. Introduction', fontsize=14)
page.insert_text((50, 130), 'Ceci est un document de test pour valider l extraction.', fontsize=11)
page.insert_text((50, 150), 'Il contient du texte et une image generee.', fontsize=11)

# Ajouter un rectangle qui fera office d'image
shape = page.new_shape()
shape.draw_rect(fitz.Rect(50, 200, 200, 300))
shape.finish(color=(0, 0, 1), fill=(0.8, 0.8, 1))
shape.commit()

page.insert_text((50, 320), 'Figure 1 : Schema de test genere.', fontsize=10)

# Page 2
page2 = doc.new_page()
page2.insert_text((50, 50), '2. Details', fontsize=14)
page2.insert_text((50, 80), 'Voici la deuxieme page du document.', fontsize=11)

doc.save('data/raw/test_cdc.pdf')
doc.close()
print('PDF de test genere avec succes dans data/raw/test_cdc.pdf')
