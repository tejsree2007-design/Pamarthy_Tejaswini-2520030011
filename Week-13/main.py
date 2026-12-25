"""
Week-13 GenAI Lab
Compare TF-IDF, BM25, and Sentence-Transformers on course-material queries.

Run:
    python main.py

The first Sentence-Transformers run downloads the model
'all-MiniLM-L6-v2'. Later runs use the locally cached model.
"""
from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "course_materials.json"
OUTPUT_DIR = ROOT / "outputs"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3


def tokenize(text: str) -> list[str]:
    """Simple lowercase word tokenizer used by BM25."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def load_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    with DATA_FILE.open("r", encoding="utf-8") as file:
        dataset = json.load(file)
    documents = dataset["documents"]
    queries = dataset["queries"]
    if not documents or not queries:
        raise ValueError("The dataset must contain at least one document and one query.")
    return documents, queries


def rank_tfidf(documents: list[dict], queries: list[dict]) -> dict[str, list[tuple[str, float]]]:
    texts = [doc["content"] for doc in documents]
    vectorizer = TfidfVectorizer(stop_words="english")
    document_matrix = vectorizer.fit_transform(texts)
    rankings = {}
    for query in queries:
        query_vector = vectorizer.transform([query["query"]])
        scores = cosine_similarity(query_vector, document_matrix).ravel()
        order = np.argsort(-scores)
        rankings[query["id"]] = [
            (documents[i]["id"], float(scores[i])) for i in order
        ]
    return rankings


def rank_bm25(documents: list[dict], queries: list[dict]) -> dict[str, list[tuple[str, float]]]:
    tokenized_documents = [tokenize(doc["content"]) for doc in documents]
    model = BM25Okapi(tokenized_documents)
    rankings = {}
    for query in queries:
        scores = model.get_scores(tokenize(query["query"]))
        order = np.argsort(-scores)
        rankings[query["id"]] = [
            (documents[i]["id"], float(scores[i])) for i in order
        ]
    return rankings


def rank_sentence_transformers(
    documents: list[dict], queries: list[dict]
) -> dict[str, list[tuple[str, float]]]:
    print(f"\nLoading embedding model: {MODEL_NAME}")
    print("The first run may take a few minutes while the model downloads.")
    model = SentenceTransformer(MODEL_NAME)

    document_texts = [doc["content"] for doc in documents]
    query_texts = [query["query"] for query in queries]

    document_embeddings = model.encode(
        document_texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=True
    )
    query_embeddings = model.encode(
        query_texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=True
    )

    scores_matrix = np.matmul(query_embeddings, document_embeddings.T)
    rankings = {}
    for query_index, query in enumerate(queries):
        order = np.argsort(-scores_matrix[query_index])
        rankings[query["id"]] = [
            (documents[i]["id"], float(scores_matrix[query_index, i]))
            for i in order
        ]
    return rankings


def calculate_metrics(
    rankings: dict[str, list[tuple[str, float]]],
    queries: list[dict],
    k: int = TOP_K
) -> dict[str, float]:
    precisions, recalls, reciprocal_ranks = [], [], []

    for query in queries:
        relevant = set(query["relevant_doc_ids"])
        ranked_ids = [doc_id for doc_id, _ in rankings[query["id"]]]
        top_ids = ranked_ids[:k]

        hits = sum(1 for doc_id in top_ids if doc_id in relevant)
        precisions.append(hits / k if k else 0.0)
        recalls.append(hits / len(relevant) if relevant else 0.0)

        first_relevant_rank = next(
            (rank for rank, doc_id in enumerate(ranked_ids, start=1)
             if doc_id in relevant),
            None
        )
        reciprocal_ranks.append(
            1.0 / first_relevant_rank if first_relevant_rank else 0.0
        )

    return {
        f"Precision@{k}": float(np.mean(precisions)),
        f"Recall@{k}": float(np.mean(recalls)),
        "MRR": float(np.mean(reciprocal_ranks)),
    }


def save_outputs(
    documents: list[dict],
    queries: list[dict],
    all_rankings: dict[str, dict[str, list[tuple[str, float]]]],
    metric_results: dict[str, dict[str, float]],
) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    doc_lookup = {doc["id"]: doc for doc in documents}
    detail_rows = []
    for method, rankings in all_rankings.items():
        for query in queries:
            for rank, (doc_id, score) in enumerate(rankings[query["id"]][:TOP_K], start=1):
                detail_rows.append({
                    "method": method,
                    "query_id": query["id"],
                    "query": query["query"],
                    "rank": rank,
                    "document_id": doc_id,
                    "document_title": doc_lookup[doc_id]["title"],
                    "score": round(score, 6),
                    "relevant": doc_id in set(query["relevant_doc_ids"]),
                })

    details_path = OUTPUT_DIR / "retrieval_results.csv"
    pd.DataFrame(detail_rows).to_csv(details_path, index=False)

    summary_rows = []
    for method, metrics in metric_results.items():
        summary_rows.append({"method": method, **metrics})
    summary_path = OUTPUT_DIR / "evaluation_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    print("\nTOP RESULTS FOR EACH QUERY")
    print("-" * 72)
    for query in queries:
        print(f"\nQuery: {query['query']}")
        for method, rankings in all_rankings.items():
            top = rankings[query["id"]][:TOP_K]
            titles = [doc_lookup[doc_id]["title"] for doc_id, _ in top]
            print(f"  {method}:")
            for position, title in enumerate(titles, start=1):
                print(f"    {position}. {title}")

    print("\nEVALUATION SUMMARY")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(f"\nSaved detailed rankings: {details_path}")
    print(f"Saved evaluation metrics: {summary_path}")


def main() -> None:
    print("=" * 72)
    print("WEEK-13: TF-IDF vs BM25 vs SENTENCE-TRANSFORMERS")
    print("=" * 72)

    documents, queries = load_dataset()
    print(f"Loaded {len(documents)} course-material documents.")
    print(f"Loaded {len(queries)} search queries.")

    all_rankings = {}
    metric_results = {}

    methods = [
        ("TF-IDF", rank_tfidf),
        ("BM25", rank_bm25),
        ("Sentence-Transformers", rank_sentence_transformers),
    ]

    for method_name, method_function in methods:
        print(f"\nRunning {method_name}...")
        start = time.perf_counter()
        rankings = method_function(documents, queries)
        elapsed = time.perf_counter() - start
        all_rankings[method_name] = rankings
        metric_results[method_name] = calculate_metrics(rankings, queries)
        metric_results[method_name]["Runtime_seconds"] = round(elapsed, 3)
        print(f"{method_name} completed in {elapsed:.3f} seconds.")

    save_outputs(documents, queries, all_rankings, metric_results)
    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except ModuleNotFoundError as error:
        print(f"\nMissing library: {error}")
        print("Install dependencies using: python -m pip install -r requirements.txt")
        sys.exit(1)
    except Exception as error:
        print(f"\nExperiment stopped: {error}")
        raise
