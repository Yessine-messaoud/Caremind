# Evaluation — mode `full`

80 questions, LLM `qwen2.5:7b` (ollama), embeddings `bge-m3`, reranker `BAAI/bge-reranker-base`, top-k 5, judge `openai/gpt-oss-120b` (groq).

| Variant | Hit@5 | MRR@5 | Ctx precision | Ctx recall | Correct refusals | False refusals | Faithfulness | Answer relevancy | Router acc. | Service acc. | Citation prec. | Avg tokens | p50 (ms) | p95 (ms) | Cost/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense_filters` | 95.5% | 0.839 | 82.9% | 93.7% | 71.4% | 1.5% | 95.3% | 81.5% | 95.0% | 77.8% | 72.8% | 1354 | 6583 | 11973 | 0.00 € |
