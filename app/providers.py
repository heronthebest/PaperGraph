"""Dual-provider LLM router (Ollama + Gemini) with strict 2/16 mark-weighted prompts."""

from __future__ import annotations

import re
from typing import Any, Literal

import httpx

from app.rag import Settings, settings as default_settings

ProviderChoice = Literal["ollama", "gemini", "auto"]
ProviderUsed = Literal["ollama", "gemini"]

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
SIMPLE_SECTION_HEADING = "### Simple Explanation"


def mark_instructions(marks: int) -> str:
    """Return strict exam-answer formatting instructions for ONLY 2-mark or 16-mark questions."""
    if marks == 2:
        return (
            "Write a crisp, exam-ready 2-mark answer: give a clear definition plus "
            "1 key formula/property OR 2-3 tight bullet points. "
            "Keep it concise with no long derivations or filler."
        )
    if marks == 16:
        return (
            "Write a full university 16-mark exam answer using these exact sections:\n"
            "### Introduction\n"
            "### Core Theory/Concepts\n"
            "### Step-by-Step Derivation or Working\n"
            "### Diagram/Table\n"
            "(Include a concise ASCII diagram or Markdown table if relevant, or a brief labeled placeholder describing the required figure.)\n"
            "### Applications/Edge Cases\n"
            "### Summary"
        )
    raise ValueError(f"Unsupported marks value '{marks}'. Only 2 and 16 are supported.")


def format_context_chunks(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit [chunk_id | page] tags."""
    blocks: list[str] = []
    for chunk in chunks:
        chunk_id = chunk.get("id") or chunk.get("chunk_id") or "unknown"
        page = chunk.get("page")
        page_label = f"p.{page}" if page is not None else "p.?"
        text = (chunk.get("text") or "").strip()
        blocks.append(f"[{chunk_id} | {page_label}]\n{text}")
    return "\n\n---\n\n".join(blocks)


def build_citations(
    chunks: list[dict[str, Any]],
    snippet_length: int = 220,
) -> list[dict[str, Any]]:
    """Build source-grounded citation objects from retrieved chunks."""
    citations: list[dict[str, Any]] = []
    for chunk in chunks:
        text = " ".join((chunk.get("text") or "").split())
        snippet = text[:snippet_length] + ("..." if len(text) > snippet_length else "")
        citations.append(
            {
                "chunk_id": chunk.get("id") or chunk.get("chunk_id") or "",
                "page": chunk.get("page"),
                "filename": chunk.get("filename", ""),
                "subject": chunk.get("subject", ""),
                "score": chunk.get("score"),
                "snippet": snippet,
            }
        )
    return citations


def build_prompt(
    chunks: list[dict[str, Any]],
    question: str,
    marks: int,
    *,
    unit: str | None = None,
    simplify_concepts: bool = False,
) -> str:
    """Build a source-grounded, mark-weighted exam prompt with optional Simple Explanation."""
    context = format_context_chunks(chunks)
    instructions = mark_instructions(marks)
    unit_line = f"Syllabus Unit: {unit.strip()}\n" if unit and unit.strip() else ""

    simplify_block = ""
    if simplify_concepts:
        simplify_block = (
            "\n\nAdditional Requirement — Simple Explanation:\n"
            f"After completing the full exam-ready answer above (do NOT shorten or replace it), "
            f"append a separate section titled EXACTLY:\n{SIMPLE_SECTION_HEADING}\n"
            "In 3-5 plain-English sentences (or a simple analogy), explain the core intuition "
            "grounded strictly in the same source notes so a student can grasp it quickly."
        )

    return (
        "You are PaperGraph, a university engineering exam study assistant.\n"
        "Answer the question using ONLY the retrieved syllabus/note chunks below.\n"
        "Cite supporting chunks inline using their exact [chunk_id | p.X] tag.\n"
        'If the answer is missing from the source chunks, say: "Not found in uploaded source PDF."\n\n'
        f"{unit_line}"
        f"Target Marks: {marks}\n"
        f"Formatting Rules:\n{instructions}"
        f"{simplify_block}\n\n"
        f"Source Context:\n{context}\n\n"
        f"Question: {question.strip()}\n"
    )


def split_simple_explanation(answer_text: str) -> tuple[str, str | None]:
    """Separate an appended '### Simple Explanation' callout from the exam-ready answer."""
    pattern = re.compile(r"\n*###\s*Simple Explanation\s*\n", re.IGNORECASE)
    match = pattern.search(answer_text or "")
    if not match:
        return (answer_text or "").strip(), None
    exam_part = (answer_text[: match.start()]).strip()
    simple_part = (answer_text[match.end() :]).strip()
    return exam_part or (answer_text or "").strip(), simple_part or None


def call_ollama(
    prompt: str,
    *,
    cfg: Settings | None = None,
    timeout: float | None = None,
) -> tuple[str, str]:
    """Call local Ollama /api/chat via httpx. Returns (answer, model_used)."""
    active = cfg or default_settings
    model = active.effective_ollama_model
    url = f"{active.normalized_ollama_url}/api/chat"
    req_timeout = timeout if timeout is not None else active.ollama_timeout_seconds

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    with httpx.Client(timeout=req_timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    content = data.get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Ollama returned an empty response for model '{model}'.")
    return content.strip(), model


def call_gemini(
    prompt: str,
    *,
    cfg: Settings | None = None,
    timeout: float | None = None,
) -> tuple[str, str]:
    """Call Gemini REST API via httpx against generativelanguage.googleapis.com."""
    active = cfg or default_settings
    api_key = (active.gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    model = (active.gemini_model or "gemini-3.5-flash-lite").strip()
    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    req_timeout = timeout if timeout is not None else active.gemini_timeout_seconds

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ]
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }

    with httpx.Client(timeout=req_timeout) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            body_preview = resp.text[:400]
            if api_key in body_preview:
                body_preview = body_preview.replace(api_key, "***")
            raise RuntimeError(f"Gemini HTTP {resp.status_code}: {body_preview}")
        data = resp.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates for model '{model}'.")

    parts = candidates[0].get("content", {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise RuntimeError(f"Gemini returned empty text for model '{model}'.")
    return text, model


def generate_answer(
    chunks: list[dict[str, Any]],
    question: str,
    marks: int,
    *,
    unit: str | None = None,
    simplify_concepts: bool = False,
    provider: str | None = None,
    prefer_gemini: bool = False,
    cfg: Settings | None = None,
) -> dict[str, Any]:
    """Route a RAG question through Ollama, Gemini, or auto.

    When provider == "auto":
    - If prefer_gemini=True (batch runs) and GEMINI_API_KEY is set: try Gemini first,
      falling back to local Ollama on error/timeout/offline.
    - Otherwise (single interactive queries): try local Ollama first, falling back to
      Gemini if GEMINI_API_KEY is set.
    """
    if not chunks:
        raise ValueError("Retrieved syllabus/note chunks are required before generating an answer.")

    active = cfg or default_settings
    choice = (provider or active.llm_provider or "auto").strip().lower()
    if choice not in {"ollama", "gemini", "auto"}:
        raise ValueError(f"Unsupported provider '{choice}'. Expected 'ollama', 'gemini', or 'auto'.")

    prompt = build_prompt(
        chunks,
        question,
        marks,
        unit=unit,
        simplify_concepts=simplify_concepts,
    )

    if choice == "ollama":
        raw_answer, model_used = call_ollama(prompt, cfg=active)
        provider_used = "ollama"
        fallback_reason = None
    elif choice == "gemini":
        raw_answer, model_used = call_gemini(prompt, cfg=active)
        provider_used = "gemini"
        fallback_reason = None
    elif prefer_gemini and active.has_gemini_key:
        try:
            raw_answer, model_used = call_gemini(prompt, cfg=active)
            provider_used = "gemini"
            fallback_reason = None
        except Exception as gemini_err:
            reason = f"{type(gemini_err).__name__}: {gemini_err}"
            try:
                raw_answer, model_used = call_ollama(prompt, cfg=active)
                provider_used = "ollama"
                fallback_reason = reason
            except Exception as ollama_err:
                raise RuntimeError(
                    f"Gemini failed ({reason}) and Ollama fallback failed ({type(ollama_err).__name__}: {ollama_err})"
                ) from ollama_err
    else:
        try:
            raw_answer, model_used = call_ollama(prompt, cfg=active)
            provider_used = "ollama"
            fallback_reason = None
        except Exception as ollama_err:
            reason = f"{type(ollama_err).__name__}: {ollama_err}"
            if active.has_gemini_key:
                try:
                    raw_answer, model_used = call_gemini(prompt, cfg=active)
                    provider_used = "gemini"
                    fallback_reason = reason
                except Exception as gemini_err:
                    raise RuntimeError(
                        f"Ollama failed ({reason}) and Gemini fallback failed ({type(gemini_err).__name__}: {gemini_err})"
                    ) from gemini_err
            else:
                raise RuntimeError(
                    f"Ollama failed ({reason}) and GEMINI_API_KEY is not set for fallback."
                ) from ollama_err

    exam_answer, simple_explanation = (
        split_simple_explanation(raw_answer)
        if simplify_concepts
        else (raw_answer, None)
    )

    return {
        "answer": raw_answer,
        "exam_answer": exam_answer,
        "simple_explanation": simple_explanation,
        "provider_used": provider_used,
        "model_used": model_used,
        "fallback_reason": fallback_reason,
    }
