from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import re
import os
import sys
import textwrap
from urllib import error as urlerror
from urllib import request as urlrequest

import chromadb
from sentence_transformers import SentenceTransformer

try:
    import google.generativeai as genai
except Exception:
    genai = None

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Load .env file from backend/.env when available
try:
    from dotenv import load_dotenv
    dotenv_path = Path(__file__).resolve().parents[1] / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path)
    else:
        load_dotenv()
except ImportError:
    pass
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.rag.prompts import CHAT_SYSTEM_PROMPT, QUESTION_PROMPT, REPORT_PROMPT, REPORT_SYSTEM_PROMPT, SYSTEM_PROMPT

BASE_DIR = ROOT_DIR
RAG_DIR = BASE_DIR / "backend" / "rag"
MEDICAL_DOCS_DIR = RAG_DIR / "medical_docs"
CHROMA_DIR = RAG_DIR / "chroma_db"
COLLECTION_NAME = "retina_medical"
EXCLUDED_SOURCE_FILES = {"diabetic_retinopathy.txt"}
EMBED_MODEL_NAME = os.getenv("RAG_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "3"))
CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "150"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "phi3:mini")

if LLM_PROVIDER == "gemini" and GEMINI_API_KEY and genai is not None:
    genai.configure(api_key=GEMINI_API_KEY)


@dataclass
class RetrievedChunk:
    source: str
    chunk_id: str
    text: str
    distance: float | None = None


_embedding_model: SentenceTransformer | None = None
_client_cache: dict[str, chromadb.PersistentClient] = {}


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embedding_model


def get_client(persist_dir: Path = CHROMA_DIR) -> chromadb.PersistentClient:
    persist_dir = Path(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    cache_key = str(persist_dir.resolve())
    client = _client_cache.get(cache_key)
    if client is None:
        client = chromadb.PersistentClient(path=cache_key)
        _client_cache[cache_key] = client
    return client


def get_collection(collection_name: str = COLLECTION_NAME, persist_dir: Path = CHROMA_DIR):
    client = get_client(persist_dir)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def read_text_documents(docs_dir: Path = MEDICAL_DOCS_DIR) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    if not docs_dir.exists():
        return docs

    for path in sorted(docs_dir.glob("*.txt")):
        if path.name in EXCLUDED_SOURCE_FILES:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except Exception:
            content = path.read_text(encoding="latin-1")
        docs.append((path.name, content.strip()))
    return docs


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start += step
    return chunks


def build_index(
    docs_dir: Path = MEDICAL_DOCS_DIR,
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Build or rebuild the Chroma index from local text docs."""
    docs = read_text_documents(docs_dir)
    client = get_client(persist_dir)

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    chunk_ids: list[str] = []
    chunk_texts: list[str] = []
    chunk_metadata: list[dict[str, Any]] = []

    for source_name, content in docs:
        chunks = chunk_text(content)
        for index, chunk in enumerate(chunks):
            chunk_ids.append(f"{source_name}::{index}")
            chunk_texts.append(chunk)
            chunk_metadata.append({"source": source_name, "chunk_index": index})

    if not chunk_texts:
        return {"documents": 0, "chunks": 0, "collection": collection_name, "status": "empty"}

    embeddings = get_embedding_model().encode(
        chunk_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).tolist()

    collection.add(
        ids=chunk_ids,
        documents=chunk_texts,
        metadatas=chunk_metadata,
        embeddings=embeddings,
    )

    return {
        "documents": len(docs),
        "chunks": len(chunk_texts),
        "collection": collection_name,
        "status": "built",
    }


def ensure_index_exists() -> None:
    collection = get_collection()
    if collection.count() > 0:
        return
    build_index()


def retrieve_context(query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
    ensure_index_exists()
    collection = get_collection()
    query_embedding = get_embedding_model().encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0].tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[RetrievedChunk] = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for index, document in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) else {}
        source_name = metadata.get("source", "unknown")
        if source_name in EXCLUDED_SOURCE_FILES:
            continue
        chunks.append(
            RetrievedChunk(
                source=source_name,
                chunk_id=f"{source_name}::{metadata.get('chunk_index', index)}",
                text=document,
                distance=distances[index] if index < len(distances) else None,
            )
        )
    return chunks


def _format_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No matching medical context was retrieved from the local knowledge base."

    blocks: list[str] = []
    for chunk in chunks:
        # Redact any patient name lines from retrieved context for privacy
        redacted_text = re.sub(r"(?im)^(Patient\s*Name|Patient|Name)\s*:\s*.*$", "[REDACTED]", chunk.text)
        blocks.append(f"[{chunk.source}] {redacted_text}")
    return "\n\n".join(blocks)


def llm_generate_text(prompt: str, max_tokens: int = 512, system_prompt: str = SYSTEM_PROMPT) -> str:
    """Generate text using Gemini API with proper response handling."""
    if LLM_PROVIDER == "ollama":
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.4,
                "num_predict": max_tokens,
            },
        }

        request = urlrequest.Request(
            f"{OLLAMA_HOST}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlrequest.urlopen(request, timeout=120) as response:
                body = json.loads(response.read().decode("utf-8"))
                message = body.get("message") or {}
                text = message.get("content") or ""
                return text.strip() if text else "__LLM_UNAVAILABLE__"
        except Exception:
            return "__LLM_UNAVAILABLE__"

    if LLM_PROVIDER == "groq":
        if not GROQ_API_KEY:
            return "__LLM_UNAVAILABLE__"

        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.5,
            "max_tokens": max_tokens,
            "top_p": 0.95,
            "stream": False,
        }

        request = urlrequest.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlrequest.urlopen(request, timeout=60) as response:
                body = json.loads(response.read().decode("utf-8"))
                choices = body.get("choices") or []
                if not choices:
                    return "__LLM_UNAVAILABLE__"
                message = choices[0].get("message") or {}
                text = message.get("content") or ""
                return text.strip() if text else "__LLM_UNAVAILABLE__"
        except Exception:
            return "__LLM_UNAVAILABLE__"

    if LLM_PROVIDER == "gemini":
        if not GEMINI_API_KEY or genai is None:
            return "__LLM_UNAVAILABLE__"

        try:
            model = genai.GenerativeModel(GEMINI_MODEL)
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=0.5,
                    top_p=0.95,
                    top_k=40,
                ),
            )

            if not response:
                return "__LLM_UNAVAILABLE__"

            text = response.text if hasattr(response, 'text') else ""

            if not text:
                if hasattr(response, 'candidates') and response.candidates:
                    candidate = response.candidates[0]
                    if hasattr(candidate, 'content') and candidate.content.parts:
                        text = candidate.content.parts[0].text if hasattr(candidate.content.parts[0], 'text') else ""

            return text.strip() if text else "__LLM_UNAVAILABLE__"
        except Exception:
            return "__LLM_UNAVAILABLE__"

    return "__LLM_UNAVAILABLE__"


def compose_report(
    prediction: str,
    confidence: float,
    chunks: list[RetrievedChunk],
    query: str | None = None,
) -> str:
    """Generate a clinical report using Gemini based on model prediction and retrieved context."""
    context = _format_context(chunks)

    # Populate the concise, structured report prompt from prompts.py
    prompt = REPORT_PROMPT.format(
        prediction=prediction,
        confidence=f"{confidence:.2f}%",
        context=context,
    )

    llm_result = llm_generate_text(prompt, max_tokens=900, system_prompt=REPORT_SYSTEM_PROMPT)
    return llm_result if llm_result != "__LLM_UNAVAILABLE__" else "Ollama is unavailable, so the report could not be generated."


def compose_answer(question: str, chunks: list[RetrievedChunk]) -> str:
    """Generate an answer using Gemini based on the question and retrieved context."""
    context = _format_context(chunks)

    prompt = QUESTION_PROMPT.format(
        question=question,
        context=context,
    )

    llm_result = llm_generate_text(prompt, max_tokens=300, system_prompt=CHAT_SYSTEM_PROMPT)
    return llm_result if llm_result != "__LLM_UNAVAILABLE__" else "Ollama is unavailable, so I could not generate an answer."


def answer_question(question: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
    chunks = retrieve_context(question, top_k=top_k)
    answer = compose_answer(question, chunks)
    return {
        "query": question,
        "answer": answer,
        "retrieved": [
            {
                "source": chunk.source,
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "distance": chunk.distance,
            }
            for chunk in chunks
        ],
    }


def generate_medical_report(
    prediction: str,
    confidence: float,
    query: str | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    retrieval_query = query or f"Prediction: {prediction}. Confidence: {confidence:.2f}."
    chunks = retrieve_context(retrieval_query, top_k=top_k)

    # Build the prompt for the LLM (use the established REPORT_PROMPT)
    context = _format_context(chunks)
    prompt = REPORT_PROMPT.format(prediction=prediction, confidence=f"{confidence:.2f}%", context=context)

    # Attempt LLM generation (may return '__LLM_UNAVAILABLE__' or an error string)
    llm_result = llm_generate_text(prompt, max_tokens=1200, system_prompt=REPORT_SYSTEM_PROMPT)

    return {
        "query": retrieval_query,
        "llm_report": llm_result,
        "retrieved": [
            {
                "source": chunk.source,
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "distance": chunk.distance,
            }
            for chunk in chunks
        ],
    }


def summarize_documents() -> list[dict[str, Any]]:
    docs = read_text_documents()
    return [
        {"source": source, "characters": len(text), "preview": text[:240]}
        for source, text in docs
    ]


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Query or build the Retina AI local RAG store")
    parser.add_argument("query", nargs="?", help="Query text to retrieve context for")
    parser.add_argument("--build", action="store_true", help="Rebuild the local Chroma index")
    parser.add_argument("--report", action="store_true", help="Print a generated report instead of raw retrieval")
    parser.add_argument("--prediction", default="Diabetic Retinopathy", help="Prediction label used for report generation")
    parser.add_argument("--confidence", type=float, default=92.5, help="Prediction confidence used for report generation")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    if args.build:
        print(json.dumps(build_index(), indent=2))
    elif args.report:
        print(json.dumps(generate_medical_report(args.prediction, args.confidence, query=args.query, top_k=args.top_k), indent=2))
    elif args.query:
        print(json.dumps(answer_question(args.query, top_k=args.top_k), indent=2))
    else:
        print(json.dumps({"documents": summarize_documents()}, indent=2))
