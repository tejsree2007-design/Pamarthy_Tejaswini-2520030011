# Week 18 — RAG Evaluation Report

**Release:** v0.3.0
**Generated (UTC):** 2027-01-02 06:20:09

## Summary
- Total test questions: 2
- Correct refusal decisions: 2/2
- Accuracy: 1.000
- Refusal precision: 1.000
- Refusal recall: 1.000
- Refusal F1-score: 1.000

## Confusion matrix
| | Predicted refusal | Predicted answer |
|---|---:|---:|
| Expected refusal | 1 (TP) | 0 (FN) |
| Expected answer | 0 (FP) | 1 (TN) |

## Case results
| Case | Expected refusal | Actual refusal | Correct | Retrieved chunks | Reason |
|---|---:|---:|---:|---:|---|
| supported-1 | False | False | True | 2 | — |
| unsupported-1 | True | True | True | 3 | retrieval_below_relevance_threshold |

## Interpretation
- A false positive means an answerable question was refused.
- A false negative means an unsupported question was answered instead of refused.
- Review false positives and false negatives before changing the retrieval threshold.
- Results depend on the supplied evaluation questions, document collection, embedding model, Ollama model, and configured Chroma distance metric.

## Release notes — v0.3.0
- Added a deterministic refusal when no matching chunks are found.
- Added a configurable retrieval-distance threshold (`MAX_DISTANCE`).
- Added a model-level insufficient-context refusal check.
- Removed citations from refused responses.
- Added an evaluation script reporting refusal accuracy, precision, recall, and F1-score.
