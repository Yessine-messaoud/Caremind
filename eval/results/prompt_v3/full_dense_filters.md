# Evaluation — mode `full`

80 questions, LLM `qwen2.5:7b` (ollama), embeddings `bge-m3`, reranker `BAAI/bge-reranker-base`, top-k 5, judge `openai/gpt-oss-120b` (groq).

| Variant | Hit@5 | MRR@5 | Ctx precision | Ctx recall | Correct refusals | False refusals | Faithfulness | Answer relevancy | Router acc. | Service acc. | Citation prec. | Avg tokens | p50 (ms) | p95 (ms) | Cost/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense_filters` | 95.5% | 0.839 | 82.9% | 93.7% | 78.6% | 1.5% | 92.3% | 81.7% | 95.0% | 77.8% | 74.5% | 1381 | 6227 | 11635 | 0.00 € |
