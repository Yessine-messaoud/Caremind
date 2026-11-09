# Evaluation — mode `retrieval`

80 questions, LLM `qwen2.5:7b` (ollama), embeddings `bge-m3`, reranker `BAAI/bge-reranker-base`, top-k 5.

| Variant | Hit@5 | MRR@5 | Ctx precision | Ctx recall | Correct refusals | False refusals | p50 (ms) | p95 (ms) | Cost/query |
|---|---|---|---|---|---|---|---|---|---|
| `hybrid` | 86.4% | 0.692 | 67.8% | 84.3% | 28.6% | 0.0% | 127 | 154 | 0.00 € |
