"""Page-aware PDF RAG pipeline using Ollama nomic-embed-text and local JSON storage."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
DEFAULT_INDEX_PATH = DATA_DIR / "index.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    llm_provider: str = "ollama"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embed_model: str = "nomic-embed-text"
    ollama_chat_model: str = "llama3.2"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"

    @property
    def normalized_ollama_url(self) -> str:
        return self.ollama_base_url.rstrip("/")


settings = Settings()


def extract_pdf_pages(pdf_path: Path | str) -> list[dict[str, Any]]:
    """Extract text from each page of a PDF, keeping 1-indexed page numbers."""
    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages: list[dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        pages.append({"page": page_num, "text": text})
    return pages


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    step = chunk_size - chunk_overlap
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
        start += step
    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    filename: str,
    subject: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[dict[str, Any]]:
    """Chunk page-aware PDF text while preserving page number and metadata."""
    normalized_subject = subject.strip()
    records: list[dict[str, Any]] = []
    chunk_idx = 0

    for page_info in pages:
        page_num = int(page_info["page"])
        page_chunks = chunk_text(
            page_info.get("text", ""),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for piece in page_chunks:
            records.append(
                {
                    "id": f"{normalized_subject.lower().replace(' ', '_')}::{filename}::p{page_num}::c{chunk_idx}",
                    "filename": filename,
                    "subject": normalized_subject,
                    "page": page_num,
                    "chunk_index": chunk_idx,
                    "text": piece,
                }
            )
            chunk_idx += 1

    return records


def embed_texts(
    texts: list[str],
    *,
    base_url: str | None = None,
    model: str | None = None,
    batch_size: int = 32,
    timeout: float = 120.0,
) -> list[list[float]]:
    """Generate embeddings via Ollama's /api/embed endpoint."""
    if not texts:
        return []

    url = f"{(base_url or settings.normalized_ollama_url).rstrip('/')}/api/embed"
    embed_model = model or settings.ollama_embed_model
    all_embeddings: list[list[float]] = []

    with httpx.Client(timeout=timeout) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.post(url, json={"model": embed_model, "input": batch})
            resp.raise_for_status()
            data = resp.json()
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Ollama embed returned unexpected payload for model '{embed_model}': "
                    f"expected {len(batch)} embeddings, got {type(embeddings).__name__}"
                )
            all_embeddings.extend(embeddings)

    return all_embeddings


def load_index(index_path: Path | str = DEFAULT_INDEX_PATH) -> list[dict[str, Any]]:
    """Load the local JSON vector index."""
    path = Path(index_path)
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return []
    data = json.loads(raw)
    if isinstance(data, dict) and isinstance(data.get("chunks"), list):
        return data["chunks"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported index format in {path}")


def save_index(
    chunks: list[dict[str, Any]],
    index_path: Path | str = DEFAULT_INDEX_PATH,
) -> Path:
    """Atomically persist the local JSON vector index."""
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "embed_model": settings.ollama_embed_model,
        "count": len(chunks),
        "chunks": chunks,
    }

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            json.dump(payload, tmp_file, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return path


def get_index_stats(index_path: Path | str = DEFAULT_INDEX_PATH) -> dict[str, Any]:
    """Return summary stats about the local JSON vector index."""
    chunks = load_index(index_path)
    subjects = sorted({c.get("subject", "") for c in chunks if c.get("subject")})
    files = sorted({c.get("filename", "") for c in chunks if c.get("filename")})
    return {
        "index_path": str(Path(index_path)),
        "total_chunks": len(chunks),
        "documents": files,
        "subjects": subjects,
    }


def index_pdf(
    pdf_path: Path | str,
    subject: str,
    *,
    original_filename: str | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    index_path: Path | str = DEFAULT_INDEX_PATH,
) -> dict[str, Any]:
    """Extract, chunk, embed, and store a PDF in the local JSON index."""
    path = Path(pdf_path)
    filename = original_filename or path.name
    normalized_subject = subject.strip()
    if not normalized_subject:
        raise ValueError("subject must not be empty")

    pages = extract_pdf_pages(path)
    pages_with_text = sum(1 for p in pages if p.get("text"))
    new_chunks = chunk_pages(
        pages,
        filename=filename,
        subject=normalized_subject,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not new_chunks:
        raise ValueError("No readable text found in PDF.")

    embeddings = embed_texts([c["text"] for c in new_chunks])
    for chunk, vector in zip(new_chunks, embeddings):
        chunk["embedding"] = vector

    existing = load_index(index_path)
    subj_key = normalized_subject.lower()
    file_key = filename.lower()
    retained = [
        item
        for item in existing
        if not (
            str(item.get("subject", "")).strip().lower() == subj_key
            and str(item.get("filename", "")).strip().lower() == file_key
        )
    ]
    updated = retained + new_chunks
    saved_path = save_index(updated, index_path=index_path)

    return {
        "filename": filename,
        "subject": normalized_subject,
        "pages_total": len(pages),
        "pages_with_text": pages_with_text,
        "chunks_indexed": len(new_chunks),
        "total_chunks_in_index": len(updated),
        "index_path": str(saved_path),
    }


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def retrieve(
    query: str,
    *,
    top_k: int = 5,
    subject: str | None = None,
    index_path: Path | str = DEFAULT_INDEX_PATH,
) -> list[dict[str, Any]]:
    """Retrieve the top-k most similar chunks from data/index.json."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    chunks = load_index(index_path)
    if subject and subject.strip():
        subj_filter = subject.strip().lower()
        chunks = [
            c
            for c in chunks
            if str(c.get("subject", "")).strip().lower() == subj_filter
        ]

    if not chunks:
        return []

    query_embedding = embed_texts([cleaned_query])[0]
    scored: list[dict[str, Any]] = []
    for chunk in chunks:
        embedding = chunk.get("embedding")
        if not isinstance(embedding, list):
            continue
        score = cosine_similarity(query_embedding, embedding)
        scored.append(
            {
                "id": chunk.get("id", ""),
                "filename": chunk.get("filename", ""),
                "subject": chunk.get("subject", ""),
                "page": chunk.get("page"),
                "chunk_index": chunk.get("chunk_index"),
                "text": chunk.get("text", ""),
                "score": round(score, 4),
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[: max(1, top_k)]
