# CareMind – Assistant RAG agentique pour l'entretien et la réparation de vêtements

## Contexte
Projet portfolio destiné à démontrer des compétences en **RAG, IA générative et systèmes agentiques**, dans le domaine de la mode circulaire (gestion de garde-robe, entretien, réparation, prolongation de la durée de vie des vêtements).

L'utilisateur pose une question en langage naturel (« Comment laver mon pull en mérinos ? », « Ma veste en cuir est craquelée, que faire ? »). CareMind répond **uniquement à partir de sources indexées**, **cite ses sources**, et oriente si nécessaire vers un prestataire (pressing, retouche, cordonnerie, réparation).

Objectif qualité : un projet propre, testé, **évalué avec des métriques chiffrées**, présentable en entretien (README clair + démo).

## Stack technique
- **Langage** : Python 3.11+, typage strict (type hints partout), `ruff` + `mypy`
- **API** : FastAPI + Pydantic v2
- **Base de données** : PostgreSQL 16 + extension **pgvector**, lancé via `docker compose`
- **Embeddings** : modèle multilingue (FR/EN), par défaut `bge-m3` en local via Ollama (dim 1024, sans torch) ; `intfloat/multilingual-e5-base` via sentence-transformers possible plus tard (abstraction `Embedder` pour changer de fournisseur)
- **Recherche lexicale** : full-text search PostgreSQL (`tsvector`) pour le BM25-like
- **Reranker** : cross-encoder `BAAI/bge-reranker-base`
- **LLM** : **uniquement des sources gratuites** (aucune API payante). Par défaut Ollama en local (`qwen2.5:7b`, supporte le tool calling, GPU 6 Go), option Groq free tier (clé dans `.env`), derrière une interface `LLMClient` pour pouvoir brancher d'autres fournisseurs gratuits (Gemini / Mistral free tier)
- **Évaluation** : RAGAS + scripts maison
- **UI de démo** : Streamlit
- **Tests** : pytest

## Structure du repo
```
caremind/
├── CLAUDE.md
├── README.md
├── docker-compose.yml          # Postgres + pgvector
├── pyproject.toml
├── .env.example                # LLM_PROVIDER, GROQ_API_KEY, DATABASE_URL, ...
├── data/
│   ├── raw/                    # documents sources bruts
│   ├── processed/              # chunks JSONL
│   ├── care_symbols.json       # symboles d'étiquettes d'entretien structurés
│   ├── materials/              # fiches matières (markdown)
│   └── providers_seed.sql      # prestataires fictifs
├── src/caremind/
│   ├── config.py               # settings (pydantic-settings)
│   ├── ingestion/              # chargement, nettoyage, chunking, métadonnées
│   ├── indexing/               # embeddings + écriture pgvector
│   ├── retrieval/              # dense, lexical, hybride (RRF), reranking, filtres
│   ├── generation/             # prompts, LLMClient, réponse avec citations
│   ├── agent/                  # routeur + outils (rag_search, find_provider, read_label)
│   ├── vision/                 # extraction d'étiquette depuis une photo
│   ├── api/                    # FastAPI
│   └── db/                     # modèles, migrations, accès SQL
├── eval/
│   ├── questions.jsonl         # jeu d'éval annoté (question, réponse attendue, sources)
│   ├── run_eval.py
│   └── results/                # tableaux de résultats par variante
├── app/streamlit_app.py        # démo Streamlit (outil de dev)
├── web/                        # site Angular + Three.js (démo publique)
└── tests/
```

## Données
1. **Fiches matières** (laine, mérinos, cachemire, soie, coton, lin, denim, cuir, daim, polyester, viscose, nylon, élasthanne) : rédigées en markdown avec sections fixes : *Caractéristiques*, *Lavage*, *Séchage*, *Repassage*, *Stockage*, *Erreurs fréquentes*, *Réparations courantes*.
2. **Symboles d'étiquettes** : `care_symbols.json` (code, catégorie, signification, température max, interdictions).
3. **Guides d'entretien publics de marques** : collecte uniquement de pages publiques, en **respectant robots.txt et les conditions d'utilisation** ; conserver l'URL source et la date de collecte dans les métadonnées. Si un site l'interdit, on le saute.
4. **Prestataires fictifs** : table `providers` (nom, type de service, ville, prix indicatif, délai, matières acceptées). Données clairement fictives.

## Règles de chunking et métadonnées
- Chunking **par section** (titres markdown / HTML), pas par taille fixe ; découpe secondaire seulement si une section dépasse ~500 tokens, avec chevauchement de ~50 tokens.
- Métadonnées obligatoires par chunk : `doc_id`, `source_url` ou `source_file`, `title`, `section`, `material[]`, `garment_type[]`, `brand` (nullable), `language`, `collected_at`.

## Fonctionnement attendu
### Retrieval
- Dense (pgvector, cosine) + lexical (tsvector) fusionnés par **Reciprocal Rank Fusion**, puis reranking cross-encoder, top-k final = 5.
- **Filtrage par métadonnées** extraites de la question (matière, type de vêtement, marque) quand elles sont détectées.
- Chaque étape doit être activable/désactivable par config pour comparer les variantes en évaluation.

### Génération
- Le LLM ne répond **qu'à partir du contexte fourni**. Si le contexte ne suffit pas : il le dit clairement au lieu d'inventer.
- Chaque affirmation importante est suivie d'une citation `[n]` renvoyant à une source listée en fin de réponse.
- Réponse dans la langue de la question (FR ou EN).

### Agent (routeur)
Outils exposés au LLM :
- `rag_search(query, filters)` → chunks pertinents
- `find_provider(service_type, city, material)` → prestataires depuis PostgreSQL
- `read_label(image)` → composition + symboles extraits d'une photo d'étiquette

Routage :
- question d'entretien → `rag_search` → réponse citée
- dommage / réparation → `rag_search` (conseils) + `find_provider` (orientation)
- photo d'étiquette → `read_label` → filtres → `rag_search`
- hors sujet → refus poli, rappel du périmètre

Journaliser chaque étape (outil appelé, arguments, latence, nombre de tokens) pour l'observabilité.

### API
- `POST /ask` : `{question, city?, image?}` → `{answer, citations[], providers[], trace}`
- `POST /ingest` : relance l'ingestion (dev)
- `GET /health`

## Évaluation (priorité haute)
- `eval/questions.jsonl` : 60 à 100 questions annotées à la main (entretien, dommages, étiquettes, hors sujet, questions pièges sans réponse dans la base).
- Métriques RAGAS : faithfulness, answer relevancy, context precision, context recall.
- Métriques maison : taux de refus correct sur hors sujet/sans réponse, précision du routeur, latence p50/p95, coût moyen par requête.
- Variantes à comparer : `dense` → `hybrid` → `hybrid + rerank` → `hybrid + rerank + filtres`. Résultats exportés en tableau markdown dans `eval/results/` et repris dans le README.

## Phases de développement
1. **Fondations** : repo, pyproject, docker-compose Postgres+pgvector, config, schéma DB, tests qui tournent.
2. **Données** : fiches matières, care_symbols.json, seed prestataires, pipeline d'ingestion + chunking avec métadonnées.
3. **RAG v1 de bout en bout** : indexation dense, retrieval, génération avec citations, endpoint `/ask`.
4. **Retrieval avancé** : lexical, RRF, reranker, filtres métadonnées.
5. **Agent** : routeur + outils `rag_search` et `find_provider`, traces.
6. **Évaluation** : jeu de questions, `run_eval.py`, tableau comparatif des variantes.
7. **Vision** : `read_label` depuis photo d'étiquette.
8. **Démo & doc** : Streamlit, README (architecture, schéma, résultats d'éval, limites, pistes d'amélioration).

Chaque phase se termine par : tests verts, `ruff` et `mypy` propres, commit avec message clair.

## Conventions
- Code, noms de variables et commits **en anglais** ; README en anglais (une section résumé en français possible).
- Petites fonctions pures, testables ; pas de logique métier dans les routes FastAPI.
- Aucun secret dans le code ; tout passe par `.env`.
- Prompts versionnés dans `src/caremind/generation/prompts/`.
- Avant d'ajouter une dépendance lourde, demander.

## Commandes utiles
```
docker compose up -d
uv sync                       # ou pip install -e ".[dev]"
python -m caremind.ingestion.run
uvicorn caremind.api.main:app --reload
pytest
python eval/run_eval.py --variant hybrid_rerank
streamlit run app/streamlit_app.py
cd web && npm start            # site Angular + 3D (http://localhost:4200, API sur :8000)
```
