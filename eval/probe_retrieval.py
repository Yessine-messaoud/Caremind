"""Quick retrieval probe across variants (precursor of run_eval.py).

Usage: python eval/probe_retrieval.py
Prints hit@5 / MRR@5 / latency per variant on a few hand-labelled questions, plus the
relevance scores of an on-topic and an off-topic question (to calibrate thresholds).
"""

import sys
import time

from caremind.config import get_settings
from caremind.indexing.embedder import get_embedder
from caremind.retrieval.factory import VARIANTS, build_retriever, settings_for_variant
from caremind.retrieval.rerank import CrossEncoderReranker

PROBES: list[tuple[str, str, str]] = [
    ("Comment laver mon pull en mérinos ?", "material-merino", "Lavage"),
    ("Ma veste en cuir est craquelée, que faire ?", "material-leather", "Réparations courantes"),
    ("Mon jean est troué à l'entrejambe", "material-denim", "Réparations courantes"),
    ("À quelle température repasser du lin ?", "material-linen", "Repassage"),
    ("Que veut dire un triangle barré sur l'étiquette ?", "care-symbols", "Blanchiment"),
    ("How should I store cashmere sweaters?", "material-cashmere", "Stockage"),
    ("Mon maillot de bain a perdu son élasticité", "material-elastane", "Réparations courantes"),
    ("Comment enlever une tache de gras sur du daim ?", "material-suede", "Lavage"),
]
OFF_TOPIC = ["Quelle est la capitale de l'Australie ?", "Give me a pasta recipe"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    settings = get_settings()
    embedder = get_embedder(settings)
    reranker = CrossEncoderReranker(
        settings.reranker_model, batch_size=settings.reranker_batch_size
    )

    for variant in VARIANTS:
        retriever = build_retriever(settings_for_variant(settings, variant), embedder, reranker)
        retriever.search("warm-up", 5)
        ranks: list[int | None] = []
        start = time.perf_counter()
        for question, doc_id, section in PROBES:
            chunks = retriever.search(question, 5).chunks
            hits = [
                i for i, c in enumerate(chunks, 1) if (c.doc_id, c.section) == (doc_id, section)
            ]
            ranks.append(hits[0] if hits else None)
        ms = (time.perf_counter() - start) / len(PROBES) * 1000
        mrr = sum(1 / r for r in ranks if r) / len(PROBES)
        found = sum(1 for r in ranks if r)
        hit = f"hit@5={found}/{len(PROBES)}"
        print(f"{variant:24} {hit} MRR@5={mrr:.3f} {ms:6.0f} ms/q ranks={ranks}", flush=True)

    rerank = build_retriever(settings_for_variant(settings, "hybrid_rerank"), embedder, reranker)
    for question in [PROBES[0][0], *OFF_TOPIC]:
        chunks = rerank.search(question, 5).chunks
        rerank_scores = [round(c.rerank_score or 0.0, 4) for c in chunks]
        dense_scores = [round(c.dense_score or 0.0, 3) for c in chunks]
        print(f"{question!r}: rerank={rerank_scores} dense={dense_scores}", flush=True)


if __name__ == "__main__":
    main()
