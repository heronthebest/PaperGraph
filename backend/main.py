import io
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import chromadb
import httpx
import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from google import genai
from pydantic import BaseModel, Field
from pypdf import PdfReader

from app.pdf_command import apply_pdf_command
from app.pdf_export import export_study_sheet_pdf
from app.providers import build_citations, generate_answer, mark_instructions
from app.rag import (
    EXPORTS_DIR,
    PROJECT_ROOT,
    UPLOADS_DIR,
    get_index_stats,
    index_pdf,
    parse_question_bank,
    retrieve,
    settings,
)

STATIC_DIR = PROJECT_ROOT / "static"

load_dotenv()

app = FastAPI(title="PaperGraph Hybrid API (Gemini + Ollama)")

EMBED_MODEL = settings.ollama_embed_model
OLLAMA_MODEL = settings.effective_ollama_model
GEMINI_MODEL = settings.gemini_model

db = chromadb.PersistentClient(path="./chroma_db")
api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY")
gemini_client = genai.Client(api_key=api_key) if api_key else None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    marks: Literal[2, 16] = 2
    subject: Optional[str] = None
    unit: Optional[str] = None
    simplify_concepts: bool = False
    provider: Optional[Literal["ollama", "gemini", "auto"]] = None
    top_k: int = Field(default=5, ge=1, le=20)


class BatchQuestionItem(BaseModel):
    id: str = Field(..., min_length=1)
    marks: Literal[2, 16]
    question: str = Field(..., min_length=1)
    unit: Optional[str] = None
    simplify_concepts: Optional[bool] = None
    provider: Optional[Literal["ollama", "gemini", "auto"]] = None


class BatchQuestionsRequest(BaseModel):
    subject_code: str = Field(..., min_length=1)
    default_provider: Literal["ollama", "gemini", "auto"] = "auto"
    top_k: int = Field(default=5, ge=1, le=20)
    simplify_concepts: bool = False
    auto_pdf: bool = True
    questions: list[BatchQuestionItem] = Field(..., min_length=1)


class ParseQuestionBankRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)
    default_marks: Literal[2, 16] = 2


class CommandQuestionItem(BaseModel):
    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    marks: Literal[2, 16]
    unit: Optional[str] = None
    answer: str
    exam_answer: Optional[str] = None
    simple_explanation: Optional[str] = None
    citations: list[dict] = Field(default_factory=list)
    provider_used: Optional[str] = "gemini"
    model_used: Optional[str] = None
    fallback_reason: Optional[str] = None
    grounded: Optional[bool] = True


class PdfCommandRequest(BaseModel):
    subject_code: str = Field(..., min_length=1)
    command: str = Field(..., min_length=1)
    target_question_id: Optional[str] = None
    current_items: list[CommandQuestionItem] = Field(..., min_length=1)


class PdfRebuildRequest(BaseModel):
    subject_code: str = Field(..., min_length=1)
    default_provider: str = "auto"
    items: list[CommandQuestionItem] = Field(..., min_length=1)


def _safe_filename(name: str) -> str:
    base = Path(name or "upload.pdf").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "upload.pdf"


def _safe_subject_code(subject_code: str) -> str:
    cleaned = subject_code.strip()
    if not cleaned or not re.fullmatch(r"[A-Za-z0-9_-]+", cleaned):
        raise HTTPException(
            status_code=400,
            detail="Invalid subject_code. Use only letters, digits, hyphens, and underscores.",
        )
    return cleaned


def _render_study_sheet_markdown(
    subject_code: str,
    default_provider: str,
    results: list[dict],
) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    total_marks = sum(item["marks"] for item in results)
    providers_used = sorted(
        {item["provider_used"] for item in results if item.get("provider_used")}
    )

    lines: list[str] = [
        f"# {subject_code} — PaperGraph Study Sheet",
        "",
        f"- **Generated:** {timestamp}",
        f"- **Questions:** {len(results)}",
        f"- **Total Marks:** {total_marks}",
        f"- **Default Provider:** `{default_provider}`",
        f"- **Providers Used:** {', '.join(f'`{p}`' for p in providers_used) or '`none`'}",
        "",
        "---",
        "",
    ]

    for item in results:
        unit_suffix = f" · {item['unit']}" if item.get("unit") else ""
        lines.append(f"## {item['id']} ({item['marks']} Marks{unit_suffix})")
        lines.append("")
        lines.append(f"**Question:** {item['question']}")
        lines.append("")
        provider_line = f"`{item['provider_used']}`"
        if item.get("model_used"):
            provider_line += f" (`{item['model_used']}`)"
        if item.get("fallback_reason"):
            provider_line += f" — fallback after: {item['fallback_reason']}"
        lines.append(f"> **Provider:** {provider_line}")
        lines.append("")
        lines.append((item.get("exam_answer") or item["answer"]).strip())
        if item.get("simple_explanation"):
            lines.append("")
            lines.append("> ### Simple Explanation")
            for sline in item["simple_explanation"].strip().splitlines():
                lines.append(f"> {sline}" if sline.strip() else ">")
        lines.append("")
        lines.append("### Citations")
        lines.append("")
        citations = item.get("citations") or []
        if citations:
            for c in citations:
                page_str = f"p.{c['page']}" if c.get("page") is not None else "p.?"
                score_str = f"{c['score']}" if c.get("score") is not None else "n/a"
                lines.append(
                    f"- `[{c['chunk_id']} | {page_str}]` (score: `{score_str}`): {c['snippet']}"
                )
        else:
            lines.append("- _No matching source citations._")
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"

def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return [c.strip() for c in chunks if c.strip()]

def embed_texts(texts: list[str]) -> list[list[float]]:
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]

@app.get("/", include_in_schema=False)
def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI file static/index.html not found.")
    return FileResponse(index_file, media_type="text/html; charset=utf-8")


@app.get("/health")
def health():
    stats = get_index_stats()
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "ollama_base_url": settings.normalized_ollama_url,
        "ollama_embed_model": settings.ollama_embed_model,
        "ollama_model": settings.effective_ollama_model,
        "gemini_model": settings.gemini_model,
        "gemini_configured": settings.has_gemini_key,
        "indexed_chunks": stats["total_chunks"],
    }


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    subject: str = Form(...),
    doc_type: Literal["syllabus", "notes"] = Form("notes"),
):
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
            doc_type=doc_type,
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


@app.post("/upload-questions")
async def upload_questions_file(
    file: UploadFile = File(...),
    default_marks: int = Form(2),
):
    """Parse an uploaded question-bank PDF or TXT file into strict 2/16-mark questions."""
    if default_marks not in (2, 16):
        raise HTTPException(
            status_code=422,
            detail="default_marks must be 2 or 16.",
        )
    original_name = Path(file.filename or "").name
    ext = Path(original_name).suffix.lower()
    if ext not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF or TXT files are supported for question upload.",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded question file is empty.")

    if ext == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(raw))
            raw_text = "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to read PDF file: {exc}",
            ) from exc
    else:
        raw_text = raw.decode("utf-8-sig", errors="replace")

    if not raw_text.strip():
        raise HTTPException(
            status_code=400,
            detail="No readable question text found in the uploaded file.",
        )

    try:
        questions = parse_question_bank(raw_text, default_marks=default_marks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "filename": original_name,
        "default_marks": default_marks,
        "total_questions": len(questions),
        "questions": questions,
    }


@app.post("/questions/parse")
def parse_questions(req: ParseQuestionBankRequest):
    """Parse question-bank text into structured {id, question, marks (2|16), unit} items."""
    try:
        questions = parse_question_bank(req.raw_text, default_marks=req.default_marks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "total_questions": len(questions),
        "default_marks": req.default_marks,
        "questions": questions,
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
            "unit": req.unit,
            "grounded": False,
            "provider_used": "none",
            "model_used": None,
            "fallback_reason": None,
            "answer": "No matching syllabus/note chunks found with citations. Please upload syllabus or notes PDF for this subject first.",
            "exam_answer": "No matching syllabus/note chunks found with citations. Please upload syllabus or notes PDF for this subject first.",
            "simple_explanation": None,
            "citations": [],
            "sources_count": 0,
            "sources": [],
        }

    try:
        gen = generate_answer(
            sources,
            question,
            req.marks,
            unit=req.unit,
            simplify_concepts=req.simplify_concepts,
            provider=req.provider,
            prefer_gemini=False,
            cfg=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    citations = build_citations(sources)
    return {
        "question": question,
        "marks": req.marks,
        "subject": req.subject,
        "unit": req.unit,
        "grounded": True,
        "provider_used": gen["provider_used"],
        "model_used": gen["model_used"],
        "fallback_reason": gen["fallback_reason"],
        "answer": gen["answer"],
        "exam_answer": gen["exam_answer"],
        "simple_explanation": gen["simple_explanation"],
        "citations": citations,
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


@app.post("/questions/batch")
def process_questions_batch(req: BatchQuestionsRequest):
    subject_code = _safe_subject_code(req.subject_code)
    results: list[dict] = []

    for item in req.questions:
        q_text = item.question.strip()
        if not q_text:
            raise HTTPException(
                status_code=400,
                detail=f"Question '{item.id}' must not be empty.",
            )

        try:
            sources = retrieve(q_text, top_k=req.top_k, subject=subject_code)
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Ollama embedding request failed for '{item.id}': {exc}",
            ) from exc

        if not sources:
            refusal = (
                f"No matching syllabus/note chunks found for subject '{subject_code}'. "
                "Upload syllabus or notes PDF before generating answers."
            )
            results.append(
                {
                    "id": item.id,
                    "marks": item.marks,
                    "unit": item.unit,
                    "question": q_text,
                    "grounded": False,
                    "provider_used": "none",
                    "model_used": None,
                    "fallback_reason": None,
                    "answer": refusal,
                    "exam_answer": refusal,
                    "simple_explanation": None,
                    "citations": [],
                }
            )
            continue

        chosen_provider = item.provider or req.default_provider
        use_simplify = (
            req.simplify_concepts
            if item.simplify_concepts is None
            else item.simplify_concepts
        )
        try:
            gen = generate_answer(
                sources,
                q_text,
                item.marks,
                unit=item.unit,
                simplify_concepts=use_simplify,
                provider=chosen_provider,
                prefer_gemini=True,  # batch "auto" prefers Gemini when online
                cfg=settings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (RuntimeError, httpx.HTTPError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Failed answering '{item.id}': {exc}",
            ) from exc

        results.append(
            {
                "id": item.id,
                "marks": item.marks,
                "unit": item.unit,
                "question": q_text,
                "grounded": True,
                "provider_used": gen["provider_used"],
                "model_used": gen["model_used"],
                "fallback_reason": gen["fallback_reason"],
                "answer": gen["answer"],
                "exam_answer": gen["exam_answer"],
                "simple_explanation": gen["simple_explanation"],
                "citations": build_citations(sources),
            }
        )

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = EXPORTS_DIR / f"{subject_code}.md"
    markdown = _render_study_sheet_markdown(
        subject_code=subject_code,
        default_provider=req.default_provider,
        results=results,
    )
    md_path.write_text(markdown, encoding="utf-8")

    pdf_export_path: str | None = None
    pdf_export_url: str | None = None
    if req.auto_pdf:
        pdf_path = EXPORTS_DIR / f"{subject_code}.pdf"
        export_study_sheet_pdf(
            output_path=pdf_path,
            subject_code=subject_code,
            default_provider=req.default_provider,
            results=results,
        )
        pdf_export_path = str(pdf_path)
        pdf_export_url = f"/exports/{subject_code}.pdf"

    return {
        "subject_code": subject_code,
        "default_provider": req.default_provider,
        "auto_pdf": req.auto_pdf,
        "total_questions": len(results),
        "total_marks": sum(r["marks"] for r in results),
        "export_path": str(md_path),
        "export_url": f"/exports/{subject_code}.md",
        "pdf_export_path": pdf_export_path,
        "pdf_export_url": pdf_export_url,
        "results": results,
    }


@app.get("/exports/{subject_code}.md", response_class=PlainTextResponse)
def get_export_markdown(subject_code: str):
    safe_code = _safe_subject_code(subject_code)
    export_path = EXPORTS_DIR / f"{safe_code}.md"
    if not export_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Export not found for subject '{safe_code}'.",
        )
    return PlainTextResponse(
        content=export_path.read_text(encoding="utf-8"),
        media_type="text/markdown; charset=utf-8",
    )


@app.post("/pdf/command")
def run_pdf_command(req: PdfCommandRequest):
    subject_code = _safe_subject_code(req.subject_code)
    command = req.command.strip()
    if not command:
        raise HTTPException(status_code=400, detail="command must not be empty.")

    target_id = req.target_question_id.strip() if req.target_question_id else None
    current_dicts = [item.model_dump() for item in req.current_items]

    try:
        result = apply_pdf_command(
            subject_code=subject_code,
            command=command,
            current_items=current_dicts,
            target_question_id=target_id,
            cfg=settings,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    updated_items = result["updated_items"]
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = EXPORTS_DIR / f"{subject_code}.md"
    md_path.write_text(
        _render_study_sheet_markdown(
            subject_code=subject_code,
            default_provider="command-edit",
            results=updated_items,
        ),
        encoding="utf-8",
    )
    pdf_path = EXPORTS_DIR / f"{subject_code}.pdf"
    export_study_sheet_pdf(
        output_path=pdf_path,
        subject_code=subject_code,
        default_provider="command-edit",
        results=updated_items,
    )

    return {
        "updated_items": updated_items,
        "changes_summary": result["changes_summary"],
        "pdf_url": f"/exports/{subject_code}.pdf",
        "md_url": f"/exports/{subject_code}.md",
        "provider_used": result["provider_used"],
        "model_used": result["model_used"],
    }


@app.post("/pdf/rebuild")
def rebuild_pdf_from_items(req: PdfRebuildRequest):
    """Rebuild exports/{subject_code}.pdf and .md from an exact items snapshot (e.g. Undo)."""
    subject_code = _safe_subject_code(req.subject_code)
    items = [item.model_dump() for item in req.items]

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = EXPORTS_DIR / f"{subject_code}.md"
    md_path.write_text(
        _render_study_sheet_markdown(
            subject_code=subject_code,
            default_provider=req.default_provider,
            results=items,
        ),
        encoding="utf-8",
    )
    pdf_path = EXPORTS_DIR / f"{subject_code}.pdf"
    export_study_sheet_pdf(
        output_path=pdf_path,
        subject_code=subject_code,
        default_provider=req.default_provider,
        results=items,
    )
    return {
        "status": "ok",
        "subject_code": subject_code,
        "pdf_url": f"/exports/{subject_code}.pdf",
        "md_url": f"/exports/{subject_code}.md",
        "total_questions": len(items),
    }


@app.get("/exports/{subject_code}.pdf")
def get_export_pdf(subject_code: str):
    safe_code = _safe_subject_code(subject_code)
    pdf_path = EXPORTS_DIR / f"{safe_code}.pdf"
    if not pdf_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"PDF export not found for subject '{safe_code}'.",
        )
    return FileResponse(
        path=pdf_path,
        media_type="application/pdf",
        filename=f"{safe_code}.pdf",
    )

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
    if marks not in (2, 16):
        raise HTTPException(status_code=422, detail="marks must be 2 or 16.")
    collection = db.get_or_create_collection(name=subject.lower().replace(" ", "_"))
    q_embed = embed_texts([question])[0]
    results = collection.query(query_embeddings=[q_embed], n_results=3)

    context_chunks = results["documents"][0] if results["documents"] else []
    if not context_chunks:
        return {
            "subject": subject,
            "marks": marks,
            "provider_used": "none",
            "question": question,
            "answer": "No matching syllabus/note chunks found. Upload syllabus/notes PDF first.",
            "sources_used": 0,
        }
    context = "\n---\n".join(context_chunks)
    rules = mark_instructions(marks)

    prompt = f"""You are PaperGraph, an engineering exam study assistant.
Answer the question using ONLY the source notes below. If the answer is missing from the notes, say "Not found in uploaded source PDF."

Target Mark Weightage: {marks} marks
Formatting rules:
{rules}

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
