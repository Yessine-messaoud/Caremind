"""Retrieval benchmark (R2): chunking, embeddings, lexical, fusion, reranking, filters.

Runs on an in-memory index (exact cosine search) so each variant can be re-chunked and
re-embedded without touching the production PostgreSQL index. The `section` + `bge-m3`
variant reproduces the production pgvector search; the equivalence is checked against
the R1 reference run.
"""
