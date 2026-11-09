# Evaluation — mode `retrieval`

80 questions, LLM `qwen2.5:7b` (ollama), embeddings `bge-m3`, reranker `BAAI/bge-reranker-base`, top-k 5.

| Variant | Hit@5 | MRR@5 | Ctx precision | Ctx recall | Correct refusals | False refusals | p50 (ms) | p95 (ms) | Cost/query |
|---|---|---|---|---|---|---|---|---|---|
| `dense` | 93.9% | 0.822 | 81.0% | 92.2% | 28.6% | 0.0% | 82 | 107 | 0.00 € |
| `hybrid` | 86.4% | 0.692 | 67.8% | 84.3% | 28.6% | 0.0% | 106 | 126 | 0.00 € |
| `hybrid_rerank` | 72.7% | 0.584 | 58.1% | 70.2% | 71.4% | 18.2% | 7725 | 13485 | 0.00 € |
| `hybrid_rerank_filters` | 72.7% | 0.601 | 59.8% | 69.4% | 71.4% | 19.7% | 6583 | 12336 | 0.00 € |
