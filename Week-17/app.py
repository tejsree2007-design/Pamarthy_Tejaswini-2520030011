import os
from typing import Any

import chromadb
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

load_dotenv()

# Configuration
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "rag_lab")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_store")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "chunks_20")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
TOP_K = int(os.getenv("TOP_K", "3"))

app = FastAPI(
    title="Week 17 - Grounded RAG API",
    description="Retrieves document chunks, builds context, generates grounded answers, and returns citations.",
    version="1.0.0",
)

mongo_client = None
db = None
chroma_client = None
collection = None
embedding_model = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Question to answer from stored documents")
    k: int | None = Field(default=None, ge=1, le=10, description="Number of chunks to retrieve")


class Citation(BaseModel):
    citation_id: str
    source: str
    document_id: str
    chunk_id: str
    chunk_number: int | None = None


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    retrieved_chunks: int


@app.on_event("startup")
def startup_event():
    global mongo_client, db, chroma_client, collection, embedding_model

    try:
        mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        mongo_client.admin.command("ping")
        db = mongo_client[MONGO_DB]

        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        available = [c.name for c in chroma_client.list_collections()]
        if COLLECTION_NAME not in available:
            raise RuntimeError(
                f"Chroma collection '{COLLECTION_NAME}' was not found. "
                "Run Week 14-16 first and make sure CHROMA_PATH points to its chroma_store folder."
            )
        collection = chroma_client.get_collection(COLLECTION_NAME)

        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        print("Week 17 RAG API is ready.")
    except Exception as exc:
        raise RuntimeError(f"Startup failed: {exc}") from exc


@app.get("/")
def home():
    return {
        "message": "Week 17 RAG endpoint is running.",
        "docs": "/docs",
        "ask_endpoint": "POST /ask",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mongo_connected": db is not None,
        "chroma_collection": COLLECTION_NAME if collection is not None else None,
        "embedding_model": EMBEDDING_MODEL if embedding_model is not None else None,
    }


def retrieve_chunks(question: str, k: int) -> list[dict[str, Any]]:
    query_vector = embedding_model.encode(
        [question],
        normalize_embeddings=True
    )[0].tolist()

    result = collection.query(
        query_embeddings=[query_vector],
        n_results=k,
        include=["metadatas", "distances"],
    )

    ids = result.get("ids", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    retrieved = []
    for index, chunk_id in enumerate(ids):
        chunk_doc = db.chunks.find_one({"_id": chunk_id})
        if not chunk_doc:
            continue

        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = distances[index] if index < len(distances) else None

        retrieved.append({
            "chunk_id": chunk_id,
            "doc_id": chunk_doc.get("doc_id", metadata.get("doc_id", "unknown")),
            "source": chunk_doc.get("source", "unknown"),
            "chunk_no": chunk_doc.get("chunk_no"),
            "text": chunk_doc.get("text", ""),
            "distance": distance,
        })

    return retrieved


def build_context(chunks: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    context_parts = []
    citations = []

    for number, chunk in enumerate(chunks, start=1):
        citation_id = f"[{number}]"
        context_parts.append(
            f"{citation_id} Source: {chunk['source']}\n"
            f"Document ID: {chunk['doc_id']}; Chunk ID: {chunk['chunk_id']}\n"
            f"Content: {chunk['text']}"
        )
        citations.append({
            "citation_id": citation_id,
            "source": chunk["source"],
            "document_id": chunk["doc_id"],
            "chunk_id": chunk["chunk_id"],
            "chunk_number": chunk.get("chunk_no"),
        })

    return "\n\n".join(context_parts), citations


def generate_grounded_answer(question: str, context: str) -> str:
    prompt = f"""You are a question-answering assistant. Answer using ONLY the context below.

Rules:
- Do not use outside knowledge.
- If the context does not contain enough information, say:
  "The provided documents do not contain enough information to answer this question."
- Add source citation markers such as [1] or [2] to the sentences they support.
- Do not invent citations or sources.
- Be concise and directly answer the question.

CONTEXT:
{context}

QUESTION:
{question}

GROUNDED ANSWER:
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
            },
            timeout=180,
        )
        response.raise_for_status()
        answer = response.json().get("response", "").strip()
        if not answer:
            raise RuntimeError("Ollama returned an empty response.")
        return answer
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Could not reach Ollama. Start Ollama and make sure the configured "
                f"model '{OLLAMA_MODEL}' is installed. Details: {exc}"
            ),
        ) from exc


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    if collection is None or embedding_model is None or db is None:
        raise HTTPException(status_code=503, detail="RAG service is not ready.")

    k = payload.k or TOP_K
    chunks = retrieve_chunks(payload.question, k)

    if not chunks:
        return AskResponse(
            question=payload.question,
            answer="The provided documents do not contain enough information to answer this question.",
            citations=[],
            retrieved_chunks=0,
        )

    context, citations = build_context(chunks)
    answer = generate_grounded_answer(payload.question, context)

    return AskResponse(
        question=payload.question,
        answer=answer,
        citations=[Citation(**item) for item in citations],
        retrieved_chunks=len(chunks),
    )
