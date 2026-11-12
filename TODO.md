# CareMind – TODO

> Chaque phase se termine par : tests verts, `ruff` + `mypy` propres, commit avec message clair (en anglais).

## Phase 1 – Fondations
- [x] `git init` + `.gitignore` (Python, `.env`, `data/processed/`, caches modèles)
- [x] `pyproject.toml` (Python 3.11+, deps de base, extras `[dev]` : pytest, ruff, mypy)
- [x] Config `ruff` + `mypy` strict dans `pyproject.toml`
- [x] Arborescence `src/caremind/` (config, ingestion, indexing, retrieval, generation, agent, vision, api, db) + `eval/`, `app/`, `tests/`, `data/`
- [x] `docker-compose.yml` : PostgreSQL 16 + pgvector
- [x] `.env.example` (`LLM_PROVIDER`, `GROQ_API_KEY`, `DATABASE_URL`, modèles, flags retrieval)
- [x] `config.py` avec pydantic-settings
- [x] Schéma DB : tables `documents`, `chunks` (embedding `vector`, `tsvector`, métadonnées), `providers` + index (HNSW/IVFFlat, GIN)
- [x] Migrations / script d'init SQL
- [x] Premier test pytest qui tourne (config + connexion DB)
- [x] ✅ Tests verts, ruff/mypy propres, commit

## Phase 2 – Données
- [x] Gabarit de fiche matière (sections : Caractéristiques, Lavage, Séchage, Repassage, Stockage, Erreurs fréquentes, Réparations courantes)
- [x] Rédiger les 13 fiches dans `data/materials/` : laine, mérinos, cachemire, soie, coton, lin, denim, cuir, daim, polyester, viscose, nylon, élasthanne
- [x] `data/care_symbols.json` (code, catégorie, signification, température max, interdictions)
- [x] `data/providers_seed.sql` : prestataires fictifs (nom, type de service, ville, prix indicatif, délai, matières acceptées)
- [ ] Collecte de guides publics de marques (vérifier robots.txt + CGU, stocker URL + date de collecte, sauter si interdit)
- [x] Ingestion : loaders markdown / JSON + nettoyage
- [x] Chunking par section (titres), découpe secondaire > ~500 tokens avec chevauchement ~50
- [x] Métadonnées obligatoires : `doc_id`, `source_url`/`source_file`, `title`, `section`, `material[]`, `garment_type[]`, `brand`, `language`, `collected_at`
- [x] Export chunks en JSONL dans `data/processed/`
- [x] Point d'entrée `python -m caremind.ingestion.run`
- [x] Tests : chunking, extraction de métadonnées
- [x] ✅ Tests verts, ruff/mypy propres, commit
- [ ] (reporté) Loader HTML pour les guides de marques

## Phase 3 – RAG v1 de bout en bout
- [x] Abstraction `Embedder` + implémentation `bge-m3` via Ollama (local, dim 1024)
- [x] Indexation : calcul embeddings + écriture pgvector
- [x] Retrieval dense (cosine)
- [x] Interface `LLMClient` + implémentations gratuites : Ollama (`qwen2.5:7b`, défaut) et Groq free tier
- [x] Prompts versionnés dans `src/caremind/generation/prompts/`
- [x] Génération : réponse uniquement depuis le contexte, citations `[n]`, liste des sources, refus si contexte insuffisant, langue de la question
- [x] API FastAPI : `GET /health`, `POST /ask`, `POST /ingest` (logique hors des routes)
- [x] Tests : retrieval, formatage citations, API (LLM mocké)
- [x] ✅ Tests verts, ruff/mypy propres, commit

## Phase 4 – Retrieval avancé
- [x] Recherche lexicale (`tsvector`, config FR/EN)
- [x] Fusion Reciprocal Rank Fusion (dense + lexical)
- [x] Reranker cross-encoder `BAAI/bge-reranker-base`, top-k final = 5 (extra `rerank`, torch CPU)
- [x] Mesurer les variantes : le reranker (EN/ZH) dégrade le français → non utilisé par défaut, `MIN_RERANK_SCORE=0.05` conservé
- [x] Seuil de score minimal `MIN_SCORE=0.40` (hors sujet ≈ 0.24 vs ≈ 0.6 pertinent) → refus sans appel LLM
- [x] Extraction de filtres depuis la question (matière, type de vêtement, marque)
- [x] Filtrage par métadonnées dans les requêtes SQL
- [x] Flags de config pour activer/désactiver chaque étape (variantes d'éval)
- [x] Tests : RRF (fonction pure), extraction de filtres, pipeline par variante
- [x] ✅ Tests verts, ruff/mypy propres, commit

## Phase 5 – Agent
- [x] Outil `rag_search(query, filters)`
- [x] Outil `find_provider(service_type, city, material)` (requête PostgreSQL)
- [x] Routeur (LLM + sortie JSON contrainte par schéma, repli mots-clés) : entretien / dommage-réparation / étiquette / hors sujet
- [x] Refus poli + rappel du périmètre pour le hors sujet
- [x] Traces : outil, arguments, latence, tokens par étape → champ `trace` de `/ask`
- [x] `/ask` renvoie `{answer, citations[], providers[], trace}` et accepte `city`
- [x] Tests : routage, outils, traces
- [x] Détection des refus (citations retirées, champ `refused`), correction du type de prestataire
- [x] ✅ Tests verts, ruff/mypy propres, commit

## Phase 6 – Évaluation (priorité haute)
- [x] `eval/questions.jsonl` : 80 questions annotées (39 entretien, 10 étiquettes, 17 dommages, 7 sans réponse, 7 hors sujet) avec sources, route, refus, type de prestataire
- [x] `eval/run_eval.py --variant ... --mode retrieval|full --judge`
- [x] Métriques RAGAS : faithfulness, answer relevancy (juge LLM gratuit Groq `gpt-oss-120b`, cache disque), context precision/recall (sur sources annotées)
- [x] Métriques maison : refus corrects / à tort, précision routeur et type de prestataire, précision des citations, latence p50/p95, tokens/requête (coût 0 €)
- [x] Variantes : `dense`, `dense_filters`, `hybrid`, `hybrid_rerank`, `hybrid_rerank_filters` → défaut `dense_filters`
- [x] Ablation prompt v2 vs v3 → v2 conservé (v3 : +1 refus correct, −3 pts faithfulness)
- [x] Correctif : filtres de retrieval limités aux matières citées dans la question (le routeur devinait « nylon » → +4,6 pts hit@5 de bout en bout)
- [x] Export tableaux markdown dans `eval/results/` + README
- [x] ✅ Tests verts, ruff/mypy propres, commit

## Phase 7 – Vision
- [x] `read_label(image)` : composition + symboles via Ollama `qwen2.5vl:3b` (sortie JSON contrainte par schéma)
- [x] Mapping vers le vocabulaire (matières canoniques, « laine mérinos » → merino) et `care_symbols.json` (un symbole par famille)
- [x] Conversion en filtres (fibres ≥ 10 %) → `rag_search` ; lecture citée comme source [1]
- [x] Support `image` (base64 / data URL, validée) dans `POST /ask` + route `label` (422 si image invalide)
- [x] Éval : 12 étiquettes synthétiques (`eval/make_label_images.py`), `eval/run_label_eval.py`, prompts v1 (codes) vs v2 (description)
- [x] Décision mesurée : composition fiable (94–100 %), symboles non (≤ 45 %) → `VISION_USE_SYMBOLS=false`
- [x] Tests (modèle de vision mocké)
- [x] ✅ Tests verts, ruff/mypy propres, commit
- [x] Service photo désactivé par défaut (`VISION_ENABLED=false` → HTTP 503 « indisponible »)
- [ ] Photos réelles d'étiquettes pour l'éval, puis réactivation ; modèle de vision plus grand pour les symboles

## Phase 8 – Démo & doc
- [x] `app/streamlit_app.py` : question, ville, exemples, réponse + sources + prestataires + trace (upload photo affiché « indisponible »), testé avec `AppTest`
- [ ] README (EN) : présentation, architecture + schéma, installation, commandes, résultats d'éval, limites, pistes d'amélioration, résumé FR
- [ ] Captures / GIF de démo
- [ ] ✅ Tests verts, ruff/mypy propres, commit final

## Points à valider avant d'ajouter
- [ ] Dépendances lourdes (sentence-transformers / torch, RAGAS, Streamlit) → demander avant installation
- [x] Outil de migrations → SQL brut idempotent (`caremind.db.init`)
