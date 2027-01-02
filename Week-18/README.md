# Week 18 — RAG Refusal Path and Evaluation

**Release:** v0.3.0

## Aim
Extend the Week 17 RAG API with a refusal path for unsupported questions and an evaluation report for refusal decisions.

## What changed from Week 17
1. If retrieval returns no matching chunks, the API refuses to answer.
2. Retrieved chunks above `MAX_DISTANCE` are treated as irrelevant. If every retrieved chunk is above the threshold, the API refuses.
3. The generation prompt instructs Ollama to refuse when the retrieved context is insufficient.
4. Refused responses contain no citations and include `refused: true` plus a `refusal_reason`.
5. Added `evaluate.py` to measure refusal accuracy, precision, recall, and F1-score.

## Project structure
```text
Week_18_RAG_Refusal_Evaluation/
├── app.py
├── evaluate.py
├── requirements.txt
├── .env.example
├── evaluation_dataset.example.json
├── README.md
└── RELEASE_NOTES.md
```

## Prerequisites
- Python 3.10 or newer.
- Week 14–17 setup completed.
- MongoDB running with database `rag_lab` and collection `chunks`.
- The Week 16 Chroma collection (default: `chunks_20`).
- Ollama running with the configured model (default: `llama3.2`).

## Connect existing Week 14–16 data
Copy the complete `chroma_store` folder used by Week 17 into this project folder, or set `CHROMA_PATH` in `.env` to its existing location. Do not delete the MongoDB `rag_lab.chunks` collection.

## Setup (PowerShell)
Activate the same Python virtual environment used for Week 17, then run:

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` only if your MongoDB, Chroma, Ollama, or model settings differ from Week 17.

### Relevance threshold
`MAX_DISTANCE=0.65` is a starting threshold, not a universal value. Chroma distance depends on the collection's distance metric. Use a small validation set of answerable and unsupported questions to tune this value. A lower accepted distance is stricter.

## Run the API
From the project folder:

```powershell
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000/docs`.

## Test the refusal path
Use `POST /ask` in Swagger UI.

**Answerable question:** choose a question whose answer is clearly present in the documents. A successful answer should return `refused: false` and citations.

**Unsupported question:** ask about information that is not present in the documents. If retrieval finds no relevant context, the API should return the standard refusal message, `refused: true`, and no citations.

Example response for a refusal:
```json
{
  "question": "A question not covered by the stored documents",
  "answer": "The provided documents do not contain enough information to answer this question.",
  "citations": [],
  "retrieved_chunks": 0,
  "refused": true,
  "refusal_reason": "no_matching_chunks"
}
```

The exact refusal reason can also be `retrieval_below_relevance_threshold` or `insufficient_information_in_context`.

## Generate the evaluation report
1. Copy the example dataset:

```powershell
Copy-Item evaluation_dataset.example.json evaluation_dataset.json
```

2. Edit `evaluation_dataset.json`. Replace the placeholder questions with questions based on your own stored documents. Include both answerable questions (`"expected_refusal": false`) and unsupported questions (`"expected_refusal": true`). Use a balanced set where possible.
3. Keep the API running, open another PowerShell terminal in this project folder, and run:

```powershell
python evaluate.py --dataset evaluation_dataset.json
```

The script creates `evaluation_report.md` with refusal accuracy, precision, recall, F1-score, a confusion matrix, and per-question results.

Do not report results from the placeholder dataset. The report is meaningful only after real test questions have been added and evaluated against the connected data.

## API response fields
- `question`: submitted question.
- `answer`: grounded answer or refusal message.
- `citations`: source metadata for supported answers; empty for refusals.
- `retrieved_chunks`: number of relevant chunks used (or retrieved before a threshold refusal).
- `refused`: whether the API refused to answer.
- `refusal_reason`: reason for refusal, otherwise `null`.

## Important limitations
The distance threshold is a retrieval-level filter, not proof that a question is answerable. The model-level refusal check is also not a formal guarantee against hallucinations. Evaluate with representative questions and inspect incorrect decisions. Tune `MAX_DISTANCE` for the actual Chroma collection metric and dataset.

## Expected outcome
The Week 18 API can answer questions grounded in retrieved documents, refuse unsupported questions, and produce an evaluation report for the refusal behavior.
