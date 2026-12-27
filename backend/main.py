import io
import os
import re
from pathlib import Path
from typing import Literal, Optional

import chromadb
import httpx
import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from google import genai
from pydantic import BaseModel, Field
from pypdf import PdfReader

from app.rag import (
    UPLOADS_DIR,
    get_index_stats,
    index_pdf,
    retrieve,
    settings,
)

load_dotenv()

app = FastAPI(title="PaperGraph Hybrid API (Gemini + Ollama)")

EMBED_MODEL = settings.ollama_embed_model
OLLAMA_MODEL = settings.ollama_chat_model
GEMINI_MODEL = settings.gemini_model

db = chromadb.PersistentClient(path="./chroma_db")
api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=api_key) if api_key else None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    marks: Literal[2, 5, 13, 16] = 5
    subject: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)


MARK_RULES = {
    2: "Write a concise 2-4 sentence definition/answer plus key formula or unit if applicable.",
    5: "Write a clear structured answer with bullet points, key explanation, and formulas/examples where relevant.",
    13: "Write a comprehensive exam-ready answer with clear headings, step-by-step explanation or derivation, key formulas, and a brief conclusion.",
    16: "Write a detailed full-length exam-ready answer with structured headings, complete step-by-step derivation or analysis, diagrams described in text if helpful, key formulas, applications/examples, and conclusion.",
}


def _safe_filename(name: str) -> str:
    base = Path(name or "upload.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "upload.pdf"


def _call_ollama_chat(prompt: str, timeout: float = 120.0) -> str:
    url = f"{settings.normalized_ollama_url}/api/chat"
    payload = {
        "model": settings.ollama_chat_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data["message"]["content"]


def _call_gemini_chat(prompt: str) -> str:
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    resp = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return resp.text or ""

def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return [c.strip() for c in chunks if c.strip()]

def embed_texts(texts: list[str]) -> list[list[float]]:
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]

@app.get("/health")
def health():
    stats = get_index_stats()
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "ollama_base_url": settings.normalized_ollama_url,
        "ollama_embed_model": settings.ollama_embed_model,
        "ollama_model": OLLAMA_MODEL,
        "gemini_configured": gemini_client is not None,
        "indexed_chunks": stats["total_chunks"],
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...), subject: str = Form(...)):
    cleaned_subject = subject.strip()
    if not cleaned_subject:
        raise HTTPException(status_code=400, detail="subject must not be empty.")

    original_name = Path(file.filename or "").name
    if not original_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_subject = re.sub(r"[^A-Za-z0-9_-]+", "_", cleaned_subject.lower()).strip("_") or "general"
    safe_name = _safe_filename(original_name)
    saved_path = UPLOADS_DIR / f"{safe_subject}__{safe_name}"

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    saved_path.write_bytes(raw)

    try:
        summary = index_pdf(
            saved_path,
            subject=cleaned_subject,
            original_filename=original_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama embedding request failed: {exc}",
        ) from exc

    return {
        "status": "ok",
        "saved_path": str(saved_path),
        **summary,
    }


@app.post("/ask")
def ask_question(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty.")

    try:
        sources = retrieve(question, top_k=req.top_k, subject=req.subject)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama embedding request failed during retrieval: {exc}",
        ) from exc

    if not sources:
        return {
            "question": question,
            "marks": req.marks,
            "subject": req.subject,
            "provider_used": "none",
            "model_used": None,
            "answer": "No matching source chunks found in data/index.json. Please upload a PDF first.",
            "sources_count": 0,
            "sources": [],
        }

    context_blocks = [
        f"[Source: {s['filename']}, Subject: {s['subject']}, Page {s['page']}]\n{s['text']}"
        for s in sources
    ]
    context = "\n\n---\n\n".join(context_blocks)
    rule = MARK_RULES[req.marks]

    prompt = f"""You are PaperGraph, an engineering exam study assistant.
Answer the question using ONLY the source notes below. Cite page numbers inline like (p.X) where facts appear. If the answer is missing from the notes, say "Not found in uploaded source PDF."

Target Mark Weightage: {req.marks} marks
Formatting rule: {rule}

Source Notes:
{context}

Question: {question}
"""

    preferred = (settings.llm_provider or "ollama").strip().lower()
    provider_used = ""
    model_used = ""
    answer = ""

    if preferred == "gemini" and gemini_client:
        try:
            answer = _call_gemini_chat(prompt)
            provider_used = "gemini"
            model_used = GEMINI_MODEL
        except Exception as gemini_err:
            try:
                answer = _call_ollama_chat(prompt)
                provider_used = f"ollama (fallback: {type(gemini_err).__name__})"
                model_used = settings.ollama_chat_model
            except Exception as ollama_err:
                raise HTTPException(
                    status_code=502,
                    detail=f"Both Gemini and Ollama failed: gemini={gemini_err}; ollama={ollama_err}",
                ) from ollama_err
    else:
        try:
            answer = _call_ollama_chat(prompt)
            provider_used = "ollama"
            model_used = settings.ollama_chat_model
        except Exception as ollama_err:
            if gemini_client:
                try:
                    answer = _call_gemini_chat(prompt)
                    provider_used = f"gemini (fallback: {type(ollama_err).__name__})"
                    model_used = GEMINI_MODEL
                except Exception as gemini_err:
                    raise HTTPException(
                        status_code=502,
                        detail=f"Ollama failed and Gemini fallback failed: ollama={ollama_err}; gemini={gemini_err}",
                    ) from gemini_err
            else:
                raise HTTPException(
                    status_code=502,
                    detail=f"Ollama chat failed and GEMINI_API_KEY is not set: {ollama_err}",
                ) from ollama_err

    return {
        "question": question,
        "marks": req.marks,
        "subject": req.subject,
        "provider_used": provider_used,
        "model_used": model_used,
        "answer": answer,
        "sources_count": len(sources),
        "sources": [
            {
                "filename": s["filename"],
                "subject": s["subject"],
                "page": s["page"],
                "chunk_index": s["chunk_index"],
                "score": s["score"],
                "snippet": s["text"][:220],
            }
            for s in sources
        ],
    }

@app.post("/subjects/upload")
async def upload_subject_pdf(subject: str = Form(...), file: UploadFile = File(...)):
    raw = await file.read()
    reader = PdfReader(io.BytesIO(raw))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
    chunks = chunk_text(full_text)

    if not chunks:
        return {"error": "No readable text found in PDF."}

    collection = db.get_or_create_collection(name=subject.lower().replace(" ", "_"))
    embeddings = embed_texts(chunks)
    ids = [f"{file.filename}_{i}" for i in range(len(chunks))]

    collection.upsert(ids=ids, documents=chunks, embeddings=embeddings)
    return {"subject": subject, "file": file.filename, "chunks_indexed": len(chunks)}

@app.post("/exam/answer")
async def answer_question(
    subject: str = Form(...),
    question: str = Form(...),
    marks: int = Form(...),
    provider: str = Form("gemini"),
):
    collection = db.get_or_create_collection(name=subject.lower().replace(" ", "_"))
    q_embed = embed_texts([question])[0]
    results = collection.query(query_embeddings=[q_embed], n_results=3)

    context_chunks = results["documents"][0] if results["documents"] else []
    context = "\n---\n".join(context_chunks)

    prompt = f"""You are PaperGraph, an engineering exam study assistant.
Answer the question using ONLY the source notes below. If the answer is missing from the notes, say "Not found in uploaded source PDF."

Target Mark Weightage: {marks} marks
Formatting rules:
- 2 marks: Concise 2-4 sentence definition + key formula/unit if applicable.
- 5-8 marks: Clear structured bullet points + steps/explanation.
- 13-16 marks: Full exam-ready answer with headings, step-by-step derivation, key formulas, and conclusion.

Source Notes:
{context}

Question: {question}
"""

    used_provider = provider
    answer = ""

    if provider == "gemini" and gemini_client:
        try:
            resp = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
            answer = resp.text
        except Exception as e:
            used_provider = f"ollama (fallback: {type(e).__name__})"
            resp = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": prompt}],
            )
            answer = resp["message"]["content"]
    else:
        used_provider = "ollama"
        resp = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        answer = resp["message"]["content"]

    return {
        "subject": subject,
        "marks": marks,
        "provider_used": used_provider,
        "question": question,
        "answer": answer,
        "sources_used": len(context_chunks),
    }
