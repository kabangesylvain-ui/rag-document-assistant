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

limites_et_perspectives


**3. Sauvegardez (`Ctrl+S`).**

---

## 🎯 ÉTAPE 104 — Créer le fichier `docs/limites_et_perspectives.md`

**1. Dans le dossier `docs/`, créez un fichier nommé `limites_et_perspectives.md`.**
**2. Collez ce contenu :**

```markdown
# Limites et Perspectives du Projet PFE-434

## 1. Limites actuelles

### 1.1. Océrisation (EF-5)
**Statut** : Non implémentée.
**Raison** : Le corpus de test est constitué de PDF natifs (texte extractible). L'océrisation avec Tesseract est prévue dans le cahier des charges mais n'a pas été priorisée pour des raisons de temps.
**Impact** : Les PDF scannés ne sont pas traités.
**Perspective** : Intégrer `pytesseract` dans le pipeline d'ingestion avec détection automatique des pages scannées.

### 1.2. Recherche lexicale BM25 (EF-11)
**Statut** : Non implémentée.
**Raison** : La référence BM25 devait servir de baseline pour comparer la recherche sémantique. Par manque de temps, nous avons utilisé les métriques sur la recherche vectorielle seule.
**Impact** : Impossible de quantifier le gain exact de la recherche sémantique par rapport à une recherche lexicale.
**Perspective** : Utiliser `rank_bm25` sur les passages normalisés et comparer les résultats avec la recherche vectorielle sur le même jeu de requêtes.

### 1.3. Évaluation humaine (EF-29)
**Statut** : Partielle.
**Raison** : Nous avons mesuré les métriques de pertinence (Recall, MRR, nDCG) mais pas l'exactitude et la complétude des réponses par des annotateurs humains.
**Impact** : La qualité des réponses générées n'est pas évaluée subjectivement.
**Perspective** : Faire relire 20 réponses par deux annotateurs et calculer l'accord inter-juges (Kappa de Cohen).

### 1.4. Modèle de génération
**Statut** : Mode dégradé.
**Raison** : Le modèle Qwen2.5-0.5B a été testé mais la machine de démonstration manque de RAM pour le charger en même temps que l'API et Streamlit.
**Impact** : Les réponses générées sont des extraits de texte (mode dégradé) et non des réponses synthétisées par un LLM.
**Perspective** : Utiliser une machine avec plus de RAM (16 Go minimum) ou un serveur dédié pour le LLM. Le code est prêt pour Qwen.

### 1.5. Alignement CLIP sur les schémas techniques
**Statut** : Limite connue.
**Raison** : CLIP est entraîné sur des photographies, pas sur des schémas abstraits.
**Impact** : La recherche texte→image est moins précise sur les diagrammes que sur les photos.
**Perspective** : Utiliser un modèle spécialisé (ex: `OpenCLIP` fine-tuné sur des schémas) ou passer par la voie contextuelle (légende).

### 1.6. Vidéo et audio
**Statut** : Hors périmètre (conforme au cahier des charges).
**Raison** : Le cahier des charges limite le multimodal au texte et à l'image fixe.
**Perspective** : Intégrer Whisper pour l'audio et l'extraction de keyframes pour la vidéo.

## 2. Ce qui a été ajouté (bonus)

- **VLM (BLIP)** : Description automatique des images.
- **VQA (BLIP-VQA)** : Interprétation des images (couleur, forme, texte, type).
- **Filtres** : Par document, modalité et plage de pages.
- **Scores de confiance** : Affichage des scores RRF dans l'interface.
- **Export JSON** : Téléchargement de la réponse complète.
- **Rapport PDF** : Génération automatique d'un rapport d'évaluation.

## 3. Perspectives à long terme

1. **Intégration d'un VLM plus puissant** (LLaVA, Qwen-VL) pour la compréhension fine des figures.
2. **Ajout de la recherche lexicale BM25** pour une baseline solide.
3. **Océrisation automatique** avec Tesseract.
4. **Évaluation humaine** avec des annotateurs.
5. **Déploiement en production** avec Qdrant Server et un LLM distant.
6. **Interface plus riche** (chat, historique, annotations).

## 4. Conclusion
Le projet PFE-434 a permis de construire un système RAG multimodal complet, fonctionnel et évalué. Les limites identifiées sont assumées et documentées. Les perspectives ouvertes par ce travail sont nombreuses et prometteuses.
**3. Sauvegardez (`Ctrl+S`).**

---

## 🎯 ÉTAPE 104 — Créer le fichier `docs/limites_et_perspectives.md`

**1. Dans le dossier `docs/`, créez un fichier nommé `limites_et_perspectives.md`.**
**2. Collez ce contenu :**

```markdown
# Limites et Perspectives du Projet PFE-434

## 1. Limites actuelles

### 1.1. Océrisation (EF-5)
**Statut** : Non implémentée.
**Raison** : Le corpus de test est constitué de PDF natifs (texte extractible). L'océrisation avec Tesseract est prévue dans le cahier des charges mais n'a pas été priorisée pour des raisons de temps.
**Impact** : Les PDF scannés ne sont pas traités.
**Perspective** : Intégrer `pytesseract` dans le pipeline d'ingestion avec détection automatique des pages scannées.

### 1.2. Recherche lexicale BM25 (EF-11)
**Statut** : Non implémentée.
**Raison** : La référence BM25 devait servir de baseline pour comparer la recherche sémantique. Par manque de temps, nous avons utilisé les métriques sur la recherche vectorielle seule.
**Impact** : Impossible de quantifier le gain exact de la recherche sémantique par rapport à une recherche lexicale.
**Perspective** : Utiliser `rank_bm25` sur les passages normalisés et comparer les résultats avec la recherche vectorielle sur le même jeu de requêtes.

### 1.3. Évaluation humaine (EF-29)
**Statut** : Partielle.
**Raison** : Nous avons mesuré les métriques de pertinence (Recall, MRR, nDCG) mais pas l'exactitude et la complétude des réponses par des annotateurs humains.
**Impact** : La qualité des réponses générées n'est pas évaluée subjectivement.
**Perspective** : Faire relire 20 réponses par deux annotateurs et calculer l'accord inter-juges (Kappa de Cohen).

### 1.4. Modèle de génération
**Statut** : Mode dégradé.
**Raison** : Le modèle Qwen2.5-0.5B a été testé mais la machine de démonstration manque de RAM pour le charger en même temps que l'API et Streamlit.
**Impact** : Les réponses générées sont des extraits de texte (mode dégradé) et non des réponses synthétisées par un LLM.
**Perspective** : Utiliser une machine avec plus de RAM (16 Go minimum) ou un serveur dédié pour le LLM. Le code est prêt pour Qwen.

### 1.5. Alignement CLIP sur les schémas techniques
**Statut** : Limite connue.
**Raison** : CLIP est entraîné sur des photographies, pas sur des schémas abstraits.
**Impact** : La recherche texte→image est moins précise sur les diagrammes que sur les photos.
**Perspective** : Utiliser un modèle spécialisé (ex: `OpenCLIP` fine-tuné sur des schémas) ou passer par la voie contextuelle (légende).

### 1.6. Vidéo et audio
**Statut** : Hors périmètre (conforme au cahier des charges).
**Raison** : Le cahier des charges limite le multimodal au texte et à l'image fixe.
**Perspective** : Intégrer Whisper pour l'audio et l'extraction de keyframes pour la vidéo.

## 2. Ce qui a été ajouté (bonus)

- **VLM (BLIP)** : Description automatique des images.
- **VQA (BLIP-VQA)** : Interprétation des images (couleur, forme, texte, type).
- **Filtres** : Par document, modalité et plage de pages.
- **Scores de confiance** : Affichage des scores RRF dans l'interface.
- **Export JSON** : Téléchargement de la réponse complète.
- **Rapport PDF** : Génération automatique d'un rapport d'évaluation.

## 3. Perspectives à long terme

1. **Intégration d'un VLM plus puissant** (LLaVA, Qwen-VL) pour la compréhension fine des figures.
2. **Ajout de la recherche lexicale BM25** pour une baseline solide.
3. **Océrisation automatique** avec Tesseract.
4. **Évaluation humaine** avec des annotateurs.
5. **Déploiement en production** avec Qdrant Server et un LLM distant.
6. **Interface plus riche** (chat, historique, annotations).

## 4. Conclusion
Le projet PFE-434 a permis de construire un système RAG multimodal complet, fonctionnel et évalué. Les limites identifiées sont assumées et documentées. Les perspectives ouvertes par ce travail sont nombreuses et prometteuses.