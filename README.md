# README - Agent de recherche documentaire (RAG)

Projet réalisé dans le cadre du module **Développement et déploiement d'applications intelligentes**.
Reconstruit sur l'architecture du TP de référence `sentiment-app`, adapté au RAG (Retrieval-Augmented Generation).

## Démarrage rapide

```bash
# 1. Créer l'environnement et installer les dépendances
python -m venv .venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
source .venv/bin/activate

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Vérifier l'environnement
python scripts/check_setup.py

# 4. Télécharger un vrai dataset (Wikipedia, sans authentification)
python src/download_data.py

# 5. Ingestion : chunks + embeddings + vector store (ChromaDB)
python src/ingest.py

# 6. Tester une question
python src/query.py "votre question ici"

# 7. Lancer l'API FastAPI
python -m uvicorn app.main:app --reload

# 8. Lancer l'interface Streamlit
streamlit run ui/app_streamlit.py
```

Ou avec le Makefile (Linux/macOS/Git Bash) :

```bash
make setup
make download
make ingest
make query Q="votre question"
make api
make ui
```

## Étapes du pipeline RAG

| Étape | Commande | Description |
|---|---|---|
| Téléchargement du dataset | `python src/download_data.py` | Télécharge le dataset scientifique QASPER (ArXiv CS/AI, NAACL 2021) |
| Ingestion | `python src/ingest.py` | PDF/articles → chunks → embeddings → ChromaDB |
| Recherche | `python src/query.py "Q"` | Retrieval vectoriel + seuil de pertinence |
| Génération | `python src/generate.py` | LLM + citations `[source, page]` |
| Évaluation | `python src/evaluate_rag.py` | Context Precision@3 + taux de refus hors corpus |
| API | `uvicorn app.main:app --reload` | FastAPI, endpoint POST /query |
| UI | `streamlit run ui/app_streamlit.py` | Interface Streamlit |

## Structure du projet

```
rag-document/
├── README.md
├── requirements.txt          # Dépendances figées
├── .gitignore                # Exclut .venv/, models/, data/, mlruns/, .env
├── .env.example              # Variables d'environnement à copier
├── Makefile                  # Raccourcis (setup, test, ingest, query, api, ui...)
├── pytest.ini                # Configuration pytest
├── Dockerfile                # Containerisation de l'API
├── docker-compose.yml        # API + Ollama (LLM local)
├── src/
│   ├── config.py             # Configuration centrale (chemins, hyperparamètres)
│   ├── download_data.py      # Téléchargement du vrai dataset
│   ├── ingest.py             # Ingestion : chunks + embeddings + vector store
│   ├── query.py              # Retrieval vectoriel (ChromaDB + seuil)
│   ├── generate.py           # RAG : retrieve + LLM + citations
│   ├── evaluate_rag.py       # Évaluation quantitative (Precision@3, refus)
│   └── predict.py            # (optionnel) Inférence simple
├── rag/
│   ├── chunking.py           # Chargement PDF + découpage (LangChain)
│   ├── embeddings.py         # Embeddings locaux (sentence-transformers)
│   ├── vector_store.py       # ChromaDB persistante
│   └── llm.py                # Wrapper LLM (Ollama local ou Groq)
├── app/
│   └── main.py               # API FastAPI (POST /query)
├── ui/
│   └── app_streamlit.py      # Interface Streamlit
├── data/                     # Corpus (articles, PDFs) - jamais dans Git
├── models/                   # Vector store ChromaDB + metrics.json - jamais dans Git
├── tests/                    # Tests pytest (environnement, RAG)
├── scripts/                  # setup.sh, check_setup.py
├── notebooks/                # Notebook de démonstration
└── docs/                     # Documentation / cadrage
```

## Dataset de recherche officiel : AI-ArXiv (Hugging Face & Kaggle)

Conformément aux exigences du projet RAG thématique dans le domaine de l'**Informatique et de la Recherche Scientifique**, le projet utilise le corpus officiel des articles fondateurs de l'Intelligence Artificielle et de l'Informatique :

- **Lien Hugging Face** : [huggingface.co/datasets/jamescalam/ai-arxiv-chunked](https://huggingface.co/datasets/jamescalam/ai-arxiv-chunked) (James Briggs / Pinecone AI research)
- **Lien Kaggle** : [kaggle.com/datasets/Cornell-University/arxiv](https://www.kaggle.com/datasets/Cornell-University/arxiv) (Cornell University ArXiv Dataset)
- **Source primaire** : [arxiv.org](https://arxiv.org/) (Cornell University Open Access Computer Science)
- **Domaine & utilisateurs cibles** : Chercheurs, étudiants et ingénieurs en informatique interrogeant les articles scientifiques fondateurs de l'IA et du Deep Learning
- **Articles de recherche fondateurs inclus** :
  1. *Attention Is All You Need* (Vaswani et al., 2017 - Transformers)
  2. *BERT: Pre-training of Deep Bidirectional Transformers* (Devlin et al., 2018)
  3. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (Lewis et al., 2020 - Le papier fondateur du RAG !)
  4. *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., 2021)
  5. *Deep Residual Learning for Image Recognition* (He et al., 2015 - ResNet)
- **Nature des données** : Vrais fichiers PDF scientifiques dans `data/pdfs/` et versions textuelles complètes dans `data/articles/`.
- **Questions de référence (data/questions_reference.csv)** : 15 questions scientifiques précises sur les architectures IA + 5 questions informatiques hors corpus (PostgreSQL WAL, routage BGP, ordonnanceur Linux CFS, reverse proxy Nginx, flots max) pour tester le refus déterministe anti-hallucination.

## Technologies

- **LangChain** : chargement des documents (PyPDFLoader) et découpage (RecursiveCharacterTextSplitter)
- **sentence-transformers** : embeddings locaux (all-MiniLM-L6-v2)
- **ChromaDB** : base vectorielle persistante
- **Ollama** (défaut) ou **Groq** : LLM pour la génération
- **FastAPI** : API REST
- **Streamlit** : interface utilisateur
- **MLflow** : tracking (préparé, à activer à partir de la semaine 7 du cours)
- **Docker** : containerisation de l'API

## Tests

```bash
pytest -q
```

## Architecture MLOps

Le dépôt suit l'organisation du TP `sentiment-app` adaptée au RAG :

- `dvc.yaml` : pipeline reproductible `ingest` puis `evaluate`
- `params.yaml` : chunking, modèle d'embedding, seuil et seuil de promotion
- `DVC` : versionnement des corpus et des artefacts lourds
- `MLproject` / `python_env.yaml` : rejouer les étapes avec MLflow Projects
- `mlflow.db` : suivi des expériences et des métriques RAG
- `src/promote_rag.py` : promotion basée sur `Recall@3`
- `pyproject.toml` : paquet Python installable
- `.github/workflows/ci.yml` : diagnostic, qualité, tests et build

### Corpus IEEE

Les nouveaux fichiers `data/pdfs/ieee_*.pdf` sont indexés dans une collection ChromaDB distincte (`models/chroma_ieee`) afin de préserver l'index historique PIAF/arXiv.

```powershell
python src\ingest_ieee.py
python src\evaluate_ieee.py
```

Les questions de référence sont dans `data/questions_ieee.csv`. L'interface Streamlit permet de choisir le corpus IEEE, PIAF ou arXiv. Le seuil IEEE est réglé séparément dans `params.yaml` (`evaluate.ieee_threshold`).
Pour rejouer uniquement l'indexation et l'évaluation IEEE avec DVC, utilisez `dvc repro ingest_ieee evaluate_ieee`.

```bash
make setup
make check
make pipeline
make evaluate
make promote
make test
make lint
make build
```

## Licence

Projet pédagogique - cours Développement et déploiement d'applications intelligentes.
