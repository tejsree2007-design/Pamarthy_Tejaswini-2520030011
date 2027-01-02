# Release notes — v0.3.0

## Added
- Unsupported-question refusal when retrieval returns no chunks.
- Configurable retrieval distance threshold through `MAX_DISTANCE`.
- Model-level refusal when the retrieved context is insufficient.
- Explicit `refused` and `refusal_reason` response fields.
- Evaluation script with refusal accuracy, precision, recall, F1-score, confusion matrix, and case-level results.

## Compatibility
- Continues the Week 17 FastAPI, MongoDB, ChromaDB, SentenceTransformers, and Ollama architecture.
- Uses the same default database, collection, embedding model, and Ollama model as Week 17.
- Refused responses intentionally return an empty citation list.
