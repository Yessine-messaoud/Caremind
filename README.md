# CareMind

**Agentic RAG assistant for garment care and repair**, built to extend the life of clothes.
Ask *"How do I wash my merino sweater?"* or *"My leather jacket is cracked, what can I do?"*:
CareMind answers **only from indexed sources**, **cites them**, says so when it does not know,
and points you to a real local provider (OpenStreetMap) when a repair is needed.

Runs **100 % on free models**: a local LLM through Ollama (`qwen2.5:7b` on a 6 GB laptop GPU),
local `bge-m3` embeddings, a local `qwen2.5vl:3b` vision model for care label photos,
PostgreSQL + pgvector. Groq's free tier is only used as an evaluation judge.

> Résumé en français en fin de document.

## Highlights

- **Grounded answers with verified citations** — `[n]` markers are validated against the
  retrieved sources; a refusal never carries citations; answers follow the question's
  language (FR/EN) even when sources are French.
- **Agent with a measurable router** — the LLM returns a schema-constrained JSON decision
  (route, material, garment, service type, city); tools are called deterministically and every
  step is traced (tool, arguments, latency, tokens). A keyword router takes over if the LLM
  fails.
- **Evaluation first** — 80 hand-labelled questions, ID-based retrieval metrics, router and
  refusal metrics, RAGAS-style faithfulness / answer relevancy with an LLM judge, latency
  percentiles. Every pipeline stage can be toggled to compare variants.
- **Care label photos** — a local vision model reads the fibre composition, which becomes
  retrieval filters and a cited source; symbol reading is measured and kept out of answers
  until it is reliable. The photo service is **disabled for now** (`VISION_ENABLED=false`,
  HTTP 503) until it is validated on real label photos.
- **Evidence over assumptions** — the evaluation showed that hybrid search and the
  `bge-reranker-base` cross-encoder *hurt* on this corpus, so the default pipeline is
  dense retrieval + metadata filters (see [Results](#results)).

## Architecture

```mermaid
flowchart LR
    Q[Question + city] --> R{Router<br/>LLM JSON schema<br/>keyword fallback}
    I[Label photo] --> V[read_label<br/>qwen2.5vl:3b] --> S
    R -- off_topic --> X[Polite refusal<br/>no tool call]
    R -- care --> S[rag_search]
    R -- repair --> S
    R -- repair --> P[find_provider<br/>PostgreSQL]
    S --> F[Metadata filters<br/>material / brand]
    F --> D[Dense search<br/>pgvector cosine]
    D -. optional .-> L[Lexical tsvector + RRF]
    L -. optional .-> K[Cross-encoder rerank]
    D --> G{Relevance gate}
    G -- nothing relevant --> N[Refusal without LLM call]
    G --> A[Grounded generation<br/>qwen2.5:7b, cited]
    A --> O[Answer + citations + providers + trace]
    P --> O
```

| Layer | Implementation |
|---|---|
| Ingestion | Section-based chunking of markdown sheets (secondary split > ~500 tokens, 50-token overlap), FR/EN vocabulary tagging (`material[]`, `garment_type[]`), JSONL export |
| Index | PostgreSQL 16 + pgvector (HNSW, cosine) and a language-aware generated `tsvector` |
| Retrieval | Dense, lexical, weighted RRF, cross-encoder reranking, metadata filters — each toggled by config |
| Generation | Versioned prompts, citation validation, refusal detection, sources appended automatically |
| Agent | Router + `rag_search`, `find_provider`, `read_label` (photo → composition → filters + cited source) |
| Vision | `qwen2.5vl:3b` via Ollama, JSON-schema output mapped to the vocabulary and `care_symbols.json` |
| API | FastAPI: `POST /ask`, `POST /ingest`, `GET /health` |
| Evaluation | Frozen dev/test sets, traced runs (`eval/runs/`), bootstrap CIs, paired comparisons, judge validation — see [`eval/README.md`](eval/README.md) |

## Knowledge base

Two corpora, selected with `KB_CORPUS` (see [`docs/DATA_AUDIT.md`](docs/DATA_AUDIT.md)):

- **Real sources (`KB_CORPUS=real`, the target)** — 102 documents (26 in French), about
  68,000 words, 567 chunks: care guides from fibre bodies and brands (Woolmark, C&A, Ariel,
  Levi's, Vince…), 51 stain-removal sheets from US university extension services, care
  labelling rules (FTC, GINETEX) and French Wikipedia for fibre properties. The 64 sources,
  their publisher, licence and robots.txt decision are listed in
  [`data/sources/registry.toml`](data/sources/registry.toml); `scripts/collect_sources.py`
  rebuilds the corpus. Third-party texts are indexed locally and cited by URL, never
  republished: only the registry and the collection manifest are versioned.
- **Written sheets (`KB_CORPUS=synthetic`, the original prototype)** — 13 material sheets
  written for the project. The results below were measured on them.
- **34 care-label symbols** (ISO 3758 families), in both corpora.
- **Providers** (`PROVIDERS_SOURCE`): 1,047 real dry cleaners, tailors and cobblers in 7
  French cities from OpenStreetMap (`osm`, © OpenStreetMap contributors, ODbL), or the
  25 fictional demo providers (`fictional`). Prices and lead times are not in OpenStreetMap:
  they are shown as "not listed", never invented.

## Results

> These results were measured on the **written sheets** (`KB_CORPUS=synthetic`). The evaluation
> sets re-annotated on the real corpus are ready for review
> ([`dev.v2.draft.jsonl`](eval/datasets/dev.v2.draft.jsonl), 86 questions;
> [`test.v2.draft.jsonl`](eval/datasets/test.v2.draft.jsonl), 40 new questions); the
> benchmarks will be rerun on them.

Evaluation set: [`eval/datasets/dev.jsonl`](eval/datasets/dev.jsonl), **80 hand-labelled questions**
(39 care, 10 care labels, 17 damage/repair, 7 in-domain but unanswerable, 7 off-topic;
62 FR / 18 EN), each with the expected route, refusal flag, service type and
`(doc_id, section)` sources. A test checks that every expected source exists in the index.

### Retrieval variants (no LLM)

| Variant | Hit@5 | MRR@5 | Ctx precision | Ctx recall | False refusals | p50 |
|---|---|---|---|---|---|---|
| `dense` | 93.9% | 0.822 | 81.0% | 92.2% | 0.0% | 82 ms |
| **`dense_filters`** (default) | **97.0%** | **0.854** | **84.4%** | **95.2%** | 0.0% | 107 ms |
| `hybrid` (dense + lexical, RRF) | 86.4% | 0.692 | 67.8% | 84.3% | 0.0% | 106 ms |
| `hybrid_rerank` | 72.7% | 0.584 | 58.1% | 70.2% | 18.2% | 7.7 s |
| `hybrid_rerank_filters` | 72.7% | 0.601 | 59.8% | 69.4% | 19.7% | 6.6 s |

Context precision / recall follow RAGAS's definitions, computed against the labelled sources
instead of an LLM judge. Latencies on a laptop CPU (reranker on CPU).

**What the numbers say**

- **Metadata filters help** (+3.1 pts hit@5): restricting to the material named in the question
  removes near-duplicate sections of other sheets.
- **Lexical search hurts** (−7.5 pts). PostgreSQL `ts_rank_cd` has no IDF, and the 13 sheets
  share the same vocabulary ("laver", "sécher"...), so generic sections such as *common
  mistakes* match every question. Down-weighting lexical in RRF (0.3) only recovers part of
  the loss (89.4%).
- **`bge-reranker-base` hurts a lot** (−21 pts, ×80 latency) and rejects relevant passages:
  it is trained on English and Chinese and mis-scores French text. It is, however, an
  excellent off-topic detector (≈0.0003 vs ≥0.13), a job the router already does.

### End-to-end agent

Full agent (router → tools → generation), judged by `openai/gpt-oss-120b` on Groq's free tier.
Retrieval metrics are lower than above because the query goes through the router and one
label question is misrouted as off-topic.

| Configuration | Hit@5 | Correct refusals | False refusals | Faithfulness | Answer relevancy | Citation prec. | Router acc. | p50 / p95 |
|---|---|---|---|---|---|---|---|---|
| `dense`, prompt v2 | 92.4% | 71.4% | 1.5% | 91.0% | 81.0% | 78.3% | 95.0% | 6.6 s / 11.8 s |
| **`dense_filters`, prompt v2** (default) | **95.5%** | 71.4% | 1.5% | **95.3%** | 81.5% | 72.8% | 95.0% | 6.6 s / 12.0 s |
| `dense_filters`, prompt v3 | 95.5% | 78.6% | 1.5% | 92.3% | **81.7%** | 74.5% | 95.0% | 6.2 s / 11.6 s |

*Correct refusals* is measured on the 14 off-topic and unanswerable questions; *false refusals*
on the 66 answerable ones. Cost per query is 0 € (local LLM); about 1,350 tokens per query.
Full tables: [`eval/results/`](eval/results/) (historical runs, before the R1 protocol; new runs live in `eval/runs/`).

**What the numbers say**

- **Filter only on what the user said.** The first full run reached only 90.9% hit@5: the 7B
  router *guessed* a material ("nylon" for leggings or a swimsuit) and the filter then hid the
  right sheet (elastane). Filters now use only materials and brands named in the question; the
  router's material is kept for provider matching. Hit@5 went back to 95.5%.
- **Off-topic is solved, unanswerable is not.** All off-topic questions are refused by the
  router, but in-domain questions the base cannot answer (e.g. mohair, dyeing) are refused only
  3 times out of 7: the model transfers advice from a neighbouring material. These answers drive
  most of the faithfulness loss (≈0.6 on that category).
- **Prompt v3 is not worth it.** Forbidding cross-material transfer refuses one more question
  but makes the 7B model hedge on answerable ones (−3 pts faithfulness), so v2 stays the
  default. A stricter relevance gate or a larger model are better levers.
- Variance: Ollama is not fully deterministic even at temperature 0; the provider-type metric
  (9 questions) moved between 77.8% and 88.9% across identical runs.

### Care label photos

12 synthetic care labels ([`eval/make_label_images.py`](eval/make_label_images.py): bilingual
composition text and simplified ISO 3758 pictograms, slight rotation and blur) with exact
ground truth, read by `qwen2.5vl:3b` on the laptop GPU.

| Prompt | Material P / R | % exact | Symbol P / R | p50 |
|---|---|---|---|---|
| **v1** — the model picks catalogue codes (default) | 94.1% / 94.1% | 94.1% | 45.1% / 41.8% | 4.3 s |
| v2 — the model describes each pictogram, Python maps it to a code | **100% / 100%** | **100%** | 28.2% / 20.0% | 10.1 s |

- **Composition is reliable**, so it drives the answer: fibres ≥ 10 % become retrieval filters
  and the reading is passed to the LLM as a numbered source the answer cites.
- **Symbols are not.** The 3B model misses crosses, dots and bars (the iron is read as
  "dry flat", "do not bleach" as "bleach"). Describing the pictograms instead of choosing a
  code did not help: the model returns nearly the same description for every label.
  A misread symbol is harmful advice, so symbols are read and traced but **kept out of the
  answer** (`VISION_USE_SYMBOLS=false`) until a model passes this benchmark.
- A label question takes ~50 s end to end: the vision model and the 7B LLM do not fit
  together in 6 GB of VRAM, so Ollama swaps them.

## Getting started

Requirements: Docker, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
cp .env.example .env                 # optional: GROQ_API_KEY for the evaluation judge
docker compose up -d                 # PostgreSQL 16 + pgvector
ollama pull qwen2.5:7b && ollama pull bge-m3 && ollama pull qwen2.5vl:3b
uv sync --extra dev --extra demo     # add --extra rerank for the cross-encoder variants
uv run --with trafilatura --with pypdf python scripts/collect_sources.py  # real corpus
uv run python scripts/collect_providers_osm.py                             # real providers
uv run python -m caremind.db.init
KB_CORPUS=real PROVIDERS_SOURCE=osm uv run python -m caremind.ingestion.run  # index + providers
uv run uvicorn caremind.api.main:app --reload
uv run streamlit run app/streamlit_app.py  # demo UI (in-process agent)
```

```bash
curl -s localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Ma veste en cuir est craquelée, que faire ?", "city": "Paris"}'
```

With a label photo: `"image": "<base64 PNG/JPEG>"` (a data URL is accepted). The photo
service is disabled by default and answers 503; set `VISION_ENABLED=true` to try it.

Response: `{answer, citations[], providers[], route, refused, trace[]}`.

### Tests and evaluation

```bash
uv run pytest                        # unit + integration (uses a separate caremind_test DB)
uv run ruff check . && uv run mypy
uv run python eval/run_eval.py --variant dense_filters --mode retrieval
uv run python eval/run_eval.py --variant dense_filters --mode full --judge --repeats 3
uv run python eval/compare_runs.py <run A> <run B>
uv run python eval/make_label_images.py && uv run python eval/run_label_eval.py
```

## Design choices

- **Free models only.** Ollama for generation and embeddings; embeddings run on CPU
  (`num_gpu=0`) so the 6 GB GPU is left to the LLM — this removed model swapping and cut
  generation latency from ~75 s to 3–11 s.
- **Router with structured output, not a free tool-calling loop.** A 7B model is far more
  reliable when it fills a JSON schema; the routing decision becomes a measurable metric.
- **Refusals are enforced in code, not only in the prompt.** A relevance gate skips the LLM
  when nothing relevant is retrieved, and short "the sources don't say" answers are stripped of
  their citations: prompt instructions alone did not stop the 7B model from citing while
  declining.
- **LLM judge without the `ragas` package.** Same definitions (claim-level faithfulness,
  answer relevancy through generated questions and embedding similarity), no heavy dependency,
  judge model swappable; results are cached so a rate-limited free-tier run can resume.

## Limitations

- The evaluation set was also used to choose the default variant and prompt: numbers are
  optimistic compared with a held-out set.
- The real corpus is mostly in English (three quarters of the documents) while most questions are in
  French, and it barely covers repairs: 15 dev questions answerable on the written sheets
  have no answer in it (swimwear, down jackets, split seams…).
- The judge (gpt-oss-120b) is itself an LLM; its verdicts are not human-validated.
- Latency is that of a laptop (RTX 3050 6 GB, CPU embeddings).
- Label reading is measured on synthetic images only; real photos (folds, glare, worn
  print) will be harder. Care symbols are not used in answers yet.

## Roadmap

- Care symbols: a larger vision model (`qwen2.5vl:7b`, once VRAM allows) or per-symbol
  crops; a set of real label photos.
- A multilingual reranker (`bge-reranker-v2-m3`) on GPU; BM25 with real IDF (e.g. ParadeDB)
  to retest hybrid search.
- Freeze the v2 evaluation sets and rerun the benchmarks on the real corpus.
- Repair guides (seams, zippers, down jackets) and more French sources.

## Résumé (FR)

CareMind est un assistant RAG agentique pour l'entretien et la réparation des vêtements. Il
répond uniquement à partir de sources indexées (102 documents réels : guides d'entretien,
fiches de taches universitaires, règles d'étiquetage), cite ses sources, refuse proprement hors
périmètre et oriente vers de vrais prestataires issus d'OpenStreetMap.
Une photo d'étiquette est lue par un modèle de vision local : la composition (fiable) sert de
filtre et de source citée ; les symboles, encore mal lus par un modèle 3B, sont écartés des
réponses.
Tout tourne sur des modèles gratuits (Ollama en local). L'évaluation sur 80 questions annotées
montre que la recherche dense avec filtres de métadonnées est la meilleure configuration sur ce
corpus : la recherche lexicale et le reranker `bge-reranker-base` (anglais/chinois) dégradent
les résultats.

## Licence and data

Code: [MIT](LICENSE). Data keeps its own licence: OpenStreetMap providers © OpenStreetMap
contributors (ODbL 1.0); Wikipedia excerpts CC BY-SA 4.0; FTC pages in the public domain;
every other source is © its publisher, used for local indexing with attribution and not
redistributed (see `data/sources/registry.toml`).

