# PFE-434 : Système RAG Multimodal Texte et Image

## 📋 Description
Ce projet implémente un système de Recherche Augmentée par Récupération (RAG) multimodal, capable d'indexer et de rechercher conjointement du texte et des images dans un corpus documentaire. Il utilise **LlamaIndex**, **CLIP** et **Qdrant**, et intègre des modèles Vision-Langage (VLM) et de Question-Réponse Visuelle (VQA) pour l'analyse des figures.

## 🚀 Fonctionnalités
- **Ingestion** : Extraction de texte et d'images depuis des PDF (avec déduplication et idempotence).
- **Normalisation** : Découpage en passages, association des images à leur contexte (légende, voisin).
- **Encodage** : Modèle de texte dédié (Sentence-Transformers) + CLIP pour les images.
- **Indexation** : Qdrant multi-vecteurs (texte et image).
- **Recherche** : 3 régimes (texte→texte, texte→image, image→image) avec fusion RRF.
- **Génération** : Réponses ancrées avec sources textuelles et visuelles.
- **VLM** : Description automatique des images (BLIP).
- **VQA** : Interprétation des images (couleur, forme, texte, type).
- **Interface** : Streamlit avec filtres, scores de confiance et export JSON.
- **Évaluation** : Métriques Recall@10, MRR, nDCG@10.
- **Rapport** : Génération automatique d'un PDF de résultats.

## 🛠️ Installation

### Prérequis
- Python 3.11
- Conda (recommandé)
- Docker (optionnel)

### Installation locale
```bash
# Créer l'environnement
conda create -n SYLVAIN_PFE python=3.11 -y
conda activate SYLVAIN_PFE

# Installer les dépendances
pip install -r requirements.txt

Lancer le projet

# 1. Construire l'index (à faire une fois)
python scripts/build_index.py

# 2. Lancer l'API (terminal 1)
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8010

# 3. Lancer l'interface (terminal 2)
streamlit run src/ui/app.py

L'interface est accessible sur http://localhost:8501.

Avec Docker
docker-compose up --build
📊 Évaluation
# Lancer l'évaluation
python scripts/evaluate_final.py

# Générer le rapport PDF
python scripts/generate_report.py

📁 Structure du projet

├── configs/             # Configuration
├── data/                # Corpus, index, benchmarks
├── docs/                # Documentation
├── notebooks/           # Notebooks d'exploration
├── scripts/             # Scripts d'orchestration
├── src/
│   ├── ingestion/       # Extraction PDF
│   ├── normalisation/   # Découpage et contexte
│   ├── encodage/        # Encodeurs (texte, CLIP, VLM, VQA)
│   ├── indexation/      # Qdrant
│   ├── recherche/       # Recherche et fusion
│   ├── restitution/     # Génération de réponse
│   ├── api/             # FastAPI
│   ├── ui/              # Streamlit
│   └── evaluation/      # Métriques
├── tests/               # Tests unitaires
├── Dockerfile
├── docker-compose.yml
└── requirements.txt