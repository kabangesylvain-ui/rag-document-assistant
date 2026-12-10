<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=200&section=header&text=RAG%20Multimodal&fontSize=52&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Recherche%20augment%C3%A9e%20sur%20texte%20%2B%20images&descSize=20&descAlignY=60" alt="Bannière RAG Multimodal" width="100%">

<img src="https://readme-typing-svg.herokuapp.com?font=Fira+Code&weight=600&size=20&pause=1200&color=2F81F7&center=true&vCenter=true&width=720&lines=PFE-434+%C2%B7+Syst%C3%A8me+RAG+multimodal;Texte+%E2%86%92+Texte+%C2%B7+Texte+%E2%86%92+Image+%C2%B7+Image+%E2%86%92+Image;R%C3%A9ponses+sourc%C3%A9es+avec+illustrations+cit%C3%A9es" alt="Texte animé">

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-8A2BE2)
![CLIP](https://img.shields.io/badge/CLIP-Texte%20%E2%86%94%20Image-orange)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-DC244C)
![FastAPI](https://img.shields.io/badge/FastAPI-0.114-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-pr%C3%AAt-2496ED?logo=docker&logoColor=white)
![Licence](https://img.shields.io/badge/Outils-100%25%20libres-success)

**Projet de fin d'études PFE-434 · Domaine AI Agents · Niveau Master / Ingénieur**

*Interroger un corpus documentaire illustré et obtenir une réponse sourcée, avec les passages **et** les figures qui la justifient.*

</div>

---

## 📑 Table des matières

| | Section | | Section |
|---|---------|---|---------|
| 1 | [Description du projet](#-description-du-projet) | 8 | [Évaluation](#-évaluation) |
| 2 | [Le problème central](#-le-problème-central) | 9 | [API](#-api) |
| 3 | [Objectifs](#-objectifs) | 10 | [Installation et lancement](#-installation-et-lancement) |
| 4 | [Fonctionnalités clés](#-fonctionnalités-clés) | 11 | [Structure du projet](#-structure-du-projet) |
| 5 | [Architecture](#-architecture) | 12 | [Technologies](#-technologies) |
| 6 | [Démonstration commentée](#-démonstration-commentée) | 13 | [Compétences démontrées](#-compétences-démontrées) |
| 7 | [Exigences illustrées](#-exigences-illustrées-par-les-captures) | 14 | [Limites et perspectives](#-limites-et-perspectives) |

---

## 📖 Description du projet

Ce projet implémente un système de **Recherche Augmentée par Récupération (RAG) multimodal**. Il indexe **conjointement le texte et les illustrations** d'un corpus de documents PDF, puis répond à une question en citant les deux modalités : des passages identifiés **et** les figures correspondantes, localisables dans le document d'origine.

Il accepte **deux types de requêtes** : une question en langage naturel, ou une **image** (recherche d'illustrations proches).

Le système s'appuie exclusivement sur des composants **libres et gratuits** : **LlamaIndex** pour l'orchestration, **CLIP** pour l'espace aligné texte-image, **Sentence-Transformers** pour le texte, et **Qdrant** pour l'index vectoriel. Les modèles s'exécutent **en local** : le corpus et les requêtes ne quittent pas la machine.

En complément du cahier des charges, une couche **VLM / VQA** (modèles BLIP) décrit automatiquement les images et permet de les interroger en détail.

## 🧩 Le problème central

> **Comment concevoir, avec des composants exclusivement libres, un système de recherche augmentée qui indexe conjointement le texte et les illustrations d'un corpus, répond en citant les deux modalités, accepte une requête textuelle ou une image, et établir, mesure à l'appui, ce que vaut réellement l'apport de la modalité visuelle ?**

Un RAG classique ne voit que le texte. Or une grande part de l'information d'un manuel ou d'un rapport se trouve dans ses figures. Un système purement textuel répond « voir la figure 4 » sans savoir ce qu'elle montre, et ne peut pas la retrouver si la question porte sur son contenu.

Trois difficultés propres au multimodal sont traitées :

| Difficulté | Pourquoi c'est difficile | Réponse apportée |
|------------|--------------------------|------------------|
| **Une figure sans contexte est introuvable** | Une image seule ne dit pas de quoi elle parle | Rattachement de chaque image à sa légende ou à son paragraphe voisin, avec mesure de la couverture |
| **Deux espaces de représentation** | Un encodeur de texte et CLIP ne sont pas comparables | Deux vecteurs nommés dans Qdrant, fusionnés par rang |
| **Des scores non comparables** | Les scores de deux modèles n'ont pas la même échelle | Fusion **RRF** (Reciprocal Rank Fusion), qui travaille sur les rangs |

## 🎯 Objectifs

**Objectif général :** réaliser et évaluer un système RAG multimodal sur un corpus illustré, qui restitue des réponses sourcées en texte et en images, avec trois régimes de recherche mesurés séparément.

| # | Objectif spécifique |
|---|---------------------|
| 1 | Extraire texte **et** images d'un même document, avec la page et la position de chaque illustration |
| 2 | Rattacher chaque image au texte qui la décrit (légende, paragraphe voisin, renvoi) |
| 3 | Maîtriser deux espaces de représentation distincts (texte dédié + CLIP) |
| 4 | Indexer les deux espaces dans une même collection Qdrant à vecteurs nommés, avec filtres sur métadonnées |
| 5 | Fusionner des candidats de deux modèles et garantir qu'une illustration pertinente figure dans le contexte |
| 6 | Produire des réponses **ancrées** : chaque affirmation et chaque figure citée renvoie au corpus |
| 7 | Évaluer séparément les trois régimes avec un protocole figé et reproductible |

## ✨ Fonctionnalités clés

| | Fonctionnalité | Détail |
|---|----------------|--------|
| 📥 | **Ingestion** | Extraction du texte et des images des PDF, avec déduplication et idempotence |
| ✂️ | **Normalisation** | Découpage en passages, association de chaque image à son contexte |
| 🧬 | **Encodage** | Sentence-Transformers pour le texte, CLIP pour les images |
| 🗄️ | **Indexation** | Qdrant multi-vecteurs (texte et image) avec métadonnées filtrables |
| 🔎 | **Recherche** | 3 régimes : texte→texte, texte→image, image→image, fusion RRF |
| 💬 | **Génération ancrée** | Réponse avec sources textuelles et illustrations citées |
| 👁️ | **VLM et VQA** | Description automatique des images (BLIP) et questions détaillées sur leur contenu |
| 🖥️ | **Interface** | Streamlit : filtres, scores, export JSON, ouverture du document source |
| 📏 | **Évaluation** | Recall@10, MRR, nDCG@10 et rapport PDF |

## 🧱 Architecture

```mermaid
flowchart LR
    A["📄 Documents PDF"] --> B["Ingestion<br/>texte + images"]
    B --> C["Normalisation<br/>passages + contexte d'image"]
    C --> D["Encodage<br/>Sentence-Transformers + CLIP"]
    D --> E[("Qdrant<br/>vecteurs nommés")]

    Q["❓ Requête<br/>texte ou image"] --> F["Recherche<br/>3 régimes"]
    E --> F
    F --> G["Fusion RRF"]
    G --> H["Génération ancrée"]
    H --> I["💡 Réponse<br/>passages + illustrations"]
```

### Les trois régimes de recherche

| Régime | Requête | Résultat | Modèle utilisé |
|--------|---------|----------|----------------|
| **Texte → Texte** | Une question | Passages pertinents | Encodeur de texte dédié |
| **Texte → Image** | Une question | Illustrations correspondantes | CLIP et contexte textuel de l'image |
| **Image → Image** | Une image | Illustrations proches | CLIP |

> Le texte et l'image n'utilisent pas le même modèle : un encodeur de texte seul ne sait pas comparer une phrase à une image, et CLIP, appris sur des photographies, est moins précis sur du texte pur. D'où deux vecteurs nommés, fusionnés au moment de la restitution.

## 📸 Démonstration commentée

Les captures suivent le parcours réel du système : **le document source → l'indexation → la recherche → l'analyse des images**. Chaque capture est accompagnée de ce qu'elle montre et de ce qu'elle démontre.

> Le corpus de démonstration est volontairement **petit** : 2 documents, 2 passages et 1 image (voir l'étape 2). Il sert à valider la chaîne de bout en bout, pas à mesurer des performances.

### Étape 1 · Le document source

<p align="center">
  <img src="image/pdf.png" alt="Document PDF source servi par l'API" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Un PDF de test, « Document avec une vraie image », ouvert dans le navigateur à l'adresse `localhost:8010/document/doc_c4a68ca55d7c88ac`. Il contient une phrase d'introduction, un schéma (cadre rouge avec le texte « CECI EST UNE VRAIE IMAGE ») et la légende « Figure 1 : Schema de test avec une image reelle. » |
| 🧠 **Interprétation** | Ce document est le corpus de test : une figure **avec** légende, le cas le plus favorable au rattachement image-contexte. L'identifiant `doc_c4a68ca55d7c88ac` ressemble à une empreinte du fichier, donc stable d'une ingestion à l'autre. Le document est servi **par identifiant** par l'API, et non par un chemin fourni par l'appelant, ce qui est une bonne pratique de sécurité. |
| 📎 **Cahier des charges** | EF-1 (identifiant stable), EF-26 (service par identifiant), CU-5 (remonter à la source) |

### Étape 2 · Ingestion et indexation

<p align="center">
  <img src="image/model.safetensors.png" alt="Journaux d'ingestion et d'indexation" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Les journaux du script de construction de l'index. On y voit le téléchargement du modèle `Salesforce/blip-vqa-base` (1,54 Go) avec des interruptions réseau (*Read timed out*) puis une reprise automatique. Ensuite : *« 5. Indexation dans Qdrant »*, *« Collection créée avec succès »*, **2 passages insérés**, **1 image insérée**, puis un message `SUCCESS` avec un bilan : `documents: 2, passages: 2, images: 1` et `coverage: 1.0` (`with_context: 1`, `without_context: 0`). |
| 🧠 **Interprétation** | Le pipeline d'ingestion est **opérationnel** : texte et images sont extraits, encodés et insérés dans Qdrant. Le bilan `coverage: 1.0` signifie que **100 % des images ont un contexte textuel rattaché** (aucune image orpheline), ce qui répond directement au risque central du projet, celui des figures sans légende. Les coupures réseau pendant le téléchargement du modèle montrent aussi que le téléchargement est **repris sans échec**, utile pour un premier lancement sur une connexion instable. |
| 📎 **Cahier des charges** | EF-3 (images extraites), EF-8 et EF-9 (rattachement et mesure de la couverture), EF-14 (collection à vecteurs nommés), EF-6 (ingestion rejouable) |

### Étape 3 · Première recherche : réponse et illustration

<p align="center">
  <img src="image/illustration.png" alt="Recherche multimodale : réponse et illustration citée" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Première version de l'interface « Recherche Multimodale (Texte + Image) ». La question « Que montre le schéma de test ? » produit la réponse *« Un schéma de test avec une image réelle. »*, accompagnée d'une section **Sources textuelles** (passage `doc_c4a68ca55d7c88ac_pass0000`, page 0) et d'une section **Illustrations citées** affichant l'image extraite du PDF. |
| 🧠 **Interprétation** | Le cœur du système fonctionne : une question en langage naturel retrouve **le passage et la figure** qui y répondent. Il y a deux points clés. La figure est **réellement affichée** dans l'interface (et pas seulement référencée), et chaque source porte un identifiant qui permet de la tracer. C'est ce qui distingue ce système d'un RAG textuel, qui aurait répondu « voir la figure 1 ». |
| 📎 **Cahier des charges** | CU-1 et CU-2, EF-16 et EF-17, EF-22 et EF-23 (ancrage et citation), EF-27 (affichage des illustrations) |

### Étape 4 · L'interface finale

<p align="center">
  <img src="image/vitrine.png" alt="Interface Streamlit complète" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | L'interface Streamlit finale (`localhost:8501`). Deux onglets : **« Recherche par texte »** et **« Recherche par image »**. Un panneau **Filtres** (identifiant du document, modalité, page min et max). Le bouton « Télécharger la réponse (JSON) », la réponse générée, les sources avec leur **score**, le lien « Ouvrir le document source (page 0) » et l'illustration citée. |
| 🧠 **Interprétation** | Par rapport à l'étape 3, l'interface s'est enrichie de trois capacités : **restreindre la recherche** (document, pages, modalité), **exporter** la réponse en JSON pour la rendre rejouable, et **remonter à la source** en un clic. Les deux onglets exposent les deux manières d'interroger le système (texte ou image). C'est une interface pensée pour un utilisateur métier, mais aussi pour un évaluateur qui veut vérifier les sources. |
| 📎 **Cahier des charges** | CU-4 (restreindre la recherche), CU-5 (remonter à la source), EF-15 (filtres), EF-27 |

### Étape 5 · Scores de confiance et filtres

<p align="center">
  <img src="image/scores.png" alt="Scores de confiance et deux sources textuelles" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Avec la modalité réglée sur **« Texte »**, le système renvoie **deux sources** provenant de deux documents différents (`doc_c4a68c…` page 0 et `doc_c65e10…` page 1), chacune avec le score **0,016**. La seconde source est un document « Technique manuelle - Test ». L'illustration liée au premier passage reste affichée. |
| 🧠 **Interprétation** | Le score **0,016** est caractéristique d'une fusion **RRF** : avec la constante usuelle k = 60, un candidat classé premier obtient 1/(60+1) ≈ 0,0164. Ce score exprime donc un **rang**, et non une similarité : c'est précisément ce qui permet de combiner des modèles dont les scores ne sont pas comparables. Deux sources au même score signifient que chacune est en tête d'une liste différente. L'illustration reste affichée malgré le filtre « Texte », ce qui est cohérent avec le rattachement image-contexte : la figure est retrouvée *via* le texte qui la décrit. |
| 📎 **Cahier des charges** | EF-19 (fusion sans comparer des scores d'échelles différentes), EF-16 (score et source par résultat), EF-21 (illustration présente dans le contexte) |

### Étape 6 · Remonter à la source

<p align="center">
  <img src="image/sources.png" alt="Lien vers le document source" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Sous la source textuelle apparaît le lien **« Ouvrir le document source (page 0) »**, avec la réponse, le bouton d'export JSON et l'illustration citée (score 0,016). |
| 🧠 **Interprétation** | Chaque affirmation est **vérifiable** : l'utilisateur peut ouvrir le PDF à la bonne page et contrôler lui-même la citation. Pour un système qui s'appuie sur un modèle de langage, cette **traçabilité** est essentielle, car elle permet de détecter une réponse inventée au lieu de lui faire confiance aveuglément. |
| 📎 **Cahier des charges** | CU-5, EF-22 et EF-23, ENF-11 (observabilité) |

### Étape 7 · Description automatique des images (VLM)

<p align="center">
  <img src="image/description-VLM.png" alt="Description automatique de l'image par le VLM" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Sous l'illustration citée, une ligne **« Description par l'IA : un cadre carré rouge avec les mots c'est une image »**. |
| 🧠 **Interprétation** | Un modèle vision-langage (BLIP) **décrit en langage naturel** ce que montre la figure. Cette description fait deux choses : elle rend l'image compréhensible pour un utilisateur qui ne la voit pas bien, et elle constitue un **texte supplémentaire** utilisable comme voie d'accès à l'image, utile quand une figure n'a ni légende ni renvoi. Ici, la description est fidèle à l'image (cadre rouge, texte inscrit). |
| 📎 **Cahier des charges** | Extension du périmètre : la compréhension fine d'une figure relève normalement de modèles spécialisés, elle est ici ajoutée en complément |

### Étape 8 · VLM avec plusieurs sources

<p align="center">
  <img src="image/interface-VLM.png" alt="Interface avec description VLM et plusieurs sources" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Interface avec la modalité « Texte » : la réponse, le bouton d'export JSON, **deux passages** sources (dont un deuxième document de test « Technique manuelle - Test » avec une introduction et une section « Détails »), l'illustration citée, sa **description par l'IA** et un menu déroulant **« Analyse détaillée de l'image (VQA) »**. |
| 🧠 **Interprétation** | Cette vue montre que les trois couches coexistent dans une même réponse : récupération de **plusieurs passages** de **plusieurs documents**, **illustration** associée, et **analyse visuelle** à la demande. L'analyse détaillée est proposée dans un menu repliable : elle n'est calculée que si l'utilisateur la demande, ce qui limite le coût de calcul (important car les modèles tournent en local sur CPU). |
| 📎 **Cahier des charges** | EF-16, EF-23, extension VLM et VQA |

### Étape 9 · Questions détaillées sur l'image (VQA)

<p align="center">
  <img src="image/interface-VQA.png" alt="Interface avec l'analyse VQA" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | Même interface avec la modalité **« Toutes »** : réponse, source textuelle, illustration citée, description de l'IA et, en bas, le menu **« Analyse détaillée de l'image (VQA) »**. |
| 🧠 **Interprétation** | Le **VQA** (*Visual Question Answering*) va plus loin que la description : il répond à des questions précises sur l'image (couleur, forme, texte visible). Les journaux de l'étape 2 mentionnent d'ailleurs « 4 questions posées » sur l'image au moment de l'ingestion, ce qui montre que cette analyse est préparée à l'indexation. Le résultat enrichit l'image de **métadonnées textuelles** exploitables par la recherche. |
| 📎 **Cahier des charges** | Extension du périmètre (analyse fine des figures) |

### Étape 10 · Recherche par image

<p align="center">
  <img src="image/image-to-image.png" alt="Recherche inversée par image" width="90%">
</p>

| | |
|---|---|
| 👁️ **Observation** | L'onglet de recherche par image : l'utilisateur dépose `cardiaque.jpeg` (une illustration anatomique d'un torse humain avec un organe surligné). Après un clic sur « Rechercher par image », la section **« Images similaires trouvées »** renvoie l'unique illustration du corpus, avec un score de **0,272**. |
| 🧠 **Interprétation** | Le régime **image → image** fonctionne de bout en bout : l'image déposée est encodée par CLIP, puis comparée aux images indexées dans Qdrant. Le score de 0,272 est **faible**, ce qui est cohérent : une anatomie cardiaque et un cadre rouge sur fond blanc n'ont rien en commun. Le système renvoie ici la seule image disponible, faute d'autre candidat dans ce corpus de test. Cette capture valide donc **le mécanisme**, mais pas **la pertinence** de la recherche, qui nécessite un corpus plus riche (voir « Évaluation »). Cette distinction est volontairement assumée. |
| 📎 **Cahier des charges** | CU-3, EF-18 (recherche à partir d'une image), EF-12 (encodage CLIP) |

## ✅ Exigences illustrées par les captures

| Exigence | Intitulé | Illustrée par |
|----------|----------|---------------|
| EF-1 | Identifiant stable de document | Étapes 1 et 3 (`doc_c4a68ca55d7c88ac`) |
| EF-3 | Extraction des images | Étape 2 (1 image insérée) |
| EF-8 et EF-9 | Rattachement au contexte et mesure de la couverture | Étape 2 (`coverage: 1.0`) |
| EF-14 | Collection à vecteurs nommés | Étape 2 (collection Qdrant créée) |
| EF-15 | Filtres sur métadonnées | Étapes 4 et 5 (document, modalité, pages) |
| EF-16 et EF-17 | Recherche texte → texte et texte → image | Étapes 3 à 5 |
| EF-18 | Recherche par image | Étape 10 |
| EF-19 | Fusion de scores non comparables | Étape 5 (score RRF) |
| EF-22 et EF-23 | Réponse ancrée, illustrations citées avec page | Étapes 3, 4 et 6 |
| EF-26 et EF-27 | Service par identifiant, images affichées | Étapes 1, 3 et 4 |
| CU-5 | Remonter à la source | Étapes 4 et 6 |

## 📊 Évaluation

Le projet prévoit une évaluation **séparée des trois régimes** de recherche, avec un protocole figé avant la première mesure.

| Métrique | Rôle |
|----------|------|
| **Recall@10** | Part des éléments pertinents retrouvés dans les 10 premiers résultats |
| **MRR** | Rang moyen du premier résultat pertinent |
| **nDCG@10** | Qualité du classement : récompense les bons résultats placés en haut |

Les mesures sont régénérables par scripts (dossier `scripts/`) et produisent un **rapport PDF**. Une règle de conception s'applique : **la fusion multimodale ne doit jamais dégrader le meilleur régime pris seul.**

> Les captures de ce README illustrent le fonctionnement sur un corpus de test réduit. Elles ne constituent pas une mesure de performance.

## 🔌 API

L'API FastAPI sert la recherche, la recherche par image et les documents, **par identifiant** uniquement. Elle est documentée automatiquement (OpenAPI) et accessible sur http://127.0.0.1:8010/docs une fois lancée.

## 🚀 Installation et lancement

### Prérequis

- Python 3.11
- Conda (recommandé)
- Docker (optionnel)

<details>
<summary><b>📦 Installation locale (cliquer pour déplier)</b></summary>

```bash
# Cloner le dépôt
git clone https://github.com/kabangesylvain-ui/rag-document-assistant.git
cd rag-document-assistant

# Créer et activer l'environnement
conda create -n SYLVAIN_PFE python=3.11 -y
conda activate SYLVAIN_PFE

# Installer les dépendances
pip install -r requirements.txt

# Configurer l'environnement
cp .env.example .env
```

</details>

<details open>
<summary><b>▶️ Lancer le projet</b></summary>

```bash
# 1. Construire l'index vectoriel (à faire une fois)
python scripts/build_index.py

# 2. Lancer l'API FastAPI (terminal 1)
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8010

# 3. Lancer l'interface Streamlit (terminal 2)
streamlit run src/ui/app.py
```

L'interface est accessible sur **http://localhost:8501**.

> Au premier lancement, les modèles Hugging Face (dont BLIP VQA, environ 1,5 Go) sont téléchargés automatiquement. Cette étape peut être longue selon la connexion.

</details>

<details>
<summary><b>🐳 Avec Docker (optionnel)</b></summary>

```bash
docker compose up --build
```

</details>

## 📁 Structure du projet

<details>
<summary><b>Afficher l'arborescence</b></summary>

```
rag-document-assistant/
├── configs/             # Configuration
├── data/                # Corpus, index, benchmarks
├── docs/                # Documentation (limites, perspectives...)
├── image/               # Captures d'écran du README
├── notebooks/           # Notebooks d'exploration
├── scripts/             # Scripts d'orchestration (build, évaluation...)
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
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

</details>

## 🧰 Technologies

| Domaine | Outils |
|---------|--------|
| **Orchestration RAG** | LlamaIndex |
| **Encodage texte** | Sentence-Transformers |
| **Encodage image** | CLIP |
| **Vision-langage** | BLIP (description) et BLIP VQA |
| **Base vectorielle** | Qdrant (vecteurs nommés, filtres) |
| **Fusion** | RRF (Reciprocal Rank Fusion) |
| **API** | FastAPI |
| **Interface** | Streamlit |
| **Déploiement** | Docker |

Tous les composants sont **libres et gratuits**, et s'exécutent **localement**.

## 🏆 Compétences démontrées

- Conception d'une chaîne **RAG multimodale** complète, de l'ingestion à la réponse sourcée
- Maîtrise des **espaces de représentation** (texte dédié, CLIP) et de leur fusion par **RRF**
- Utilisation avancée d'une **base vectorielle** (vecteurs nommés, filtrage côté base)
- Intégration de modèles **vision-langage** (description et questions sur les images)
- **Ancrage** et traçabilité des réponses (sources, pages, identifiants, export JSON)
- Développement d'une **API** documentée et d'une **interface** qui affiche réellement les illustrations
- Rigueur d'évaluation : protocole figé, métriques standard, reproductibilité

## 🚧 Limites et perspectives

**Limites**

- Le corpus de démonstration est **très réduit** (2 documents, 1 image). Les captures valident le fonctionnement de la chaîne, pas ses performances.
- CLIP est appris sur des **photographies** : son alignement est moins fiable sur des **schémas techniques**, ce qui justifie la seconde voie d'accès par le contexte textuel.
- Les modèles s'exécutent localement, sans GPU : le premier téléchargement est long et les temps de calcul sont plus élevés.
- Le VLM décrit une image, mais n'en lit pas finement les valeurs (courbes, tableaux).

**Perspectives**

- Évaluer les trois régimes sur un corpus illustré plus large (articles ouverts, rapports publics)
- Mesurer l'alignement texte-image par famille d'images (photos, schémas, courbes, captures)
- Ajouter un réordonnancement des premiers candidats
- Authentification de l'API et déploiement complet avec Docker

---

<div align="center">

### 👤 Auteur

**Sylvain Kabange Mbuya** · Master 2

[![GitHub](https://img.shields.io/badge/GitHub-kabangesylvain--ui-181717?logo=github)](https://github.com/kabangesylvain-ui)

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2c5364,100:0f2027&height=100&section=footer" alt="" width="100%">

</div>
