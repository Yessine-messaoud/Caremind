# Evaluation — mode `full`

80 questions, LLM `qwen2.5:7b` (ollama), embeddings `bge-m3`, reranker `BAAI/bge-reranker-base`, top-k 5, judge `openai/gpt-oss-120b` (groq).

| Variant | Hit@5 | MRR@5 | Ctx precision | Ctx recall | Correct refusals | False refusals | Faithfulness | Answer relevancy | Router acc. | Service acc. | Citation prec. | Avg tokens | p50 (ms) | p95 (ms) | Cost/query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `dense` | 92.4% | 0.807 | 79.4% | 90.7% | 71.4% | 1.5% | 91.8% | 82.2% | 95.0% | 88.9% | 78.3% | 1343 | 6643 | 11828 | 0.00 € |
