# 🔍 PFE-434 : Système RAG Multimodal (Texte et Image)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.114-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-FF4B4B)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-red)

## 📋 Description

Ce projet implémente un système de **Recherche Augmentée par Récupération (RAG) multimodal**, capable d'indexer et de rechercher conjointement du texte et des images dans un corpus documentaire. 

Développé dans le cadre du PFE-434, il utilise **LlamaIndex**, **CLIP** et **Qdrant**, et intègre des modèles Vision-Langage (VLM) et de Question-Réponse Visuelle (VQA) pour l'analyse approfondie des figures et des schémas techniques.

---

## 📸 Aperçu de l'interface

### 1. Interface principale (Recherche Multimodale)
![Interface Vitrine](image/vitrine.png)
*Recherche combinée texte + image avec affichage des sources textuelles et des illustrations citées.*

### 2. Recherche Inversée par Image (Image-to-Image)
![Recherche Image](image/image-to-image.png)
*Utilisation de l'encodeur CLIP pour retrouver des images similaires dans la base Qdrant.*

### 3. Analyse VLM & VQA (Visual Question Answering)
![Description VLM](image/description-VLM.png)
*Description automatique des images (BLIP) et interrogation détaillée sur le contenu visuel (couleur, forme, texte).*

### 4. Pipeline d'Ingestion & Indexation
![Modèle Safetensors](image/model.safetensors.png)
*Chargement des modèles HuggingFace et construction de l'index vectoriel dans Qdrant.*

### 5. Évaluation et Performances
![Scores](image/scores.png)
*Affichage des scores de confiance (RRF) et des documents sources.*

---

## 🚀 Fonctionnalités clés

- **Ingestion** : Extraction de texte et d'images depuis des PDF (avec déduplication et idempotence).
- **Normalisation** : Découpage en passages, association des images à leur contexte (légende, voisin).
- **Encodage** : Modèle de texte dédié (Sentence-Transformers) + CLIP pour les images.
- **Indexation** : Base de données vectorielle Qdrant multi-vecteurs (texte et image).
- **Recherche** : 3 régimes (texte→texte, texte→image, image→image) avec fusion RRF (Reciprocal Rank Fusion).
- **Génération** : Réponses ancrées avec sources textuelles et visuelles.
- **VLM & VQA** : Description automatique (BLIP) et interprétation visuelle.
- **Interface** : Streamlit avec filtres avancés, scores de confiance et export JSON.
- **Évaluation** : Métriques Recall@10, MRR, nDCG@10 et génération d'un rapport PDF.

---

## 🛠️ Installation et Lancement

### Prérequis
- Python 3.11
- Conda (recommandé)
- Docker (optionnel)

### Installation locale
```bash
# Créer et activer l'environnement
conda create -n SYLVAIN_PFE python=3.11 -y
conda activate SYLVAIN_PFE

Lancer le projet
# 1. Construire l'index vectoriel (à faire une fois)
python scripts/build_index.py

# 2. Lancer l'API FastAPI (Terminal 1)
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8010

# 3. Lancer l'interface Streamlit (Terminal 2)
streamlit run src/ui/app.py

L'interface est accessible sur http://localhost:8501.

📁 Structure du projet

├── configs/             # Configuration
├── data/                # Corpus, index, benchmarks
├── docs/                # Documentation (Limites, perspectives...)
├── notebooks/           # Notebooks d'exploration
├── scripts/             # Scripts d'orchestration (Build, Evaluate...)
├── src/
│   ├── ingestion/       # Extraction PDF
│   ├── normalisation/   # Découpage et contexte
│   ├── encodage/        # Encodeurs (texte, CLIP, VLM, VQA)
│   ├── indexation/      # Qdrant
│   ├── recherche/       # Recherche et fusion (RRF)
│   ├── restitution/     # Génération de réponse
│   ├── api/             # FastAPI
│   ├── ui/              # Streamlit
│   └── evaluation/      # Métriques
├── Dockerfile
├── docker-compose.yml
└── requirements.txt

# Installer les dépendances
pip install -r requirements.txt
