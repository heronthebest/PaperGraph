"""Natural-language PDF study-sheet editor powered by the google-genai SDK."""

from __future__ import annotations

import json
from typing import Any, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.providers import split_simple_explanation
from app.rag import Settings, settings as default_settings


class _EditedQuestionPayload(BaseModel):
    id: str = Field(..., description="Exact question ID from the input list (e.g. 'Q1').")
    answer: str = Field(
        ...,
        description="Updated exam-ready answer text in Markdown. Do NOT strip existing inline [chunk_id | p.X] citations.",
    )
    simple_explanation: Optional[str] = Field(
        default=None,
        description="Optional plain-English Simple Explanation callout text, or null to omit/remove it.",
    )


class _GeminiCommandOutput(BaseModel):
    changes_summary: str = Field(
        ...,
        description="Brief 1-sentence summary describing exactly what was changed.",
    )
    updated_items: list[_EditedQuestionPayload] = Field(
        ...,
        description="List of items in their desired final order. Preserve exact IDs.",
    )


def _merge_preserving_grounding(
    original_items: list[dict[str, Any]],
    returned_items: list[_EditedQuestionPayload],
    target_question_id: str | None = None,
) -> list[dict[str, Any]]:
    """Merge LLM edits back into original items while preserving all citations & metadata."""
    orig_by_id = {item["id"]: item for item in original_items}

    # Single-question targeted edit: guarantee every other question stays byte-for-byte unchanged
    if target_question_id:
        match = next((r for r in returned_items if r.id == target_question_id), None)
        merged: list[dict[str, Any]] = []
        for orig in original_items:
            if orig["id"] == target_question_id and match is not None:
                exam_ans, split_simple = split_simple_explanation(match.answer)
                simple = match.simple_explanation
                if simple is None and split_simple is not None:
                    simple = split_simple
                full_answer = exam_ans
                if simple and simple.strip():
                    full_answer = f"{exam_ans.strip()}\n\n### Simple Explanation\n{simple.strip()}"
                merged.append(
                    {
                        **orig,
                        "answer": full_answer,
                        "exam_answer": exam_ans.strip(),
                        "simple_explanation": simple.strip() if simple and simple.strip() else None,
                    }
                )
            else:
                merged.append(dict(orig))
        return merged

    # Full-list edit (supports edits, formatting, toggling simple_explanation, and reordering)
    seen: set[str] = set()
    merged = []
    for edited in returned_items:
        if edited.id not in orig_by_id or edited.id in seen:
            continue
        seen.add(edited.id)
        orig = orig_by_id[edited.id]
        exam_ans, split_simple = split_simple_explanation(edited.answer)
        simple = edited.simple_explanation
        if simple is None and split_simple is not None:
            simple = split_simple
        full_answer = exam_ans
        if simple and simple.strip():
            full_answer = f"{exam_ans.strip()}\n\n### Simple Explanation\n{simple.strip()}"
        merged.append(
            {
                **orig,
                "answer": full_answer,
                "exam_answer": exam_ans.strip(),
                "simple_explanation": simple.strip() if simple and simple.strip() else None,
            }
        )

    # Never silently drop an original question if the model forgot it
    for orig in original_items:
        if orig["id"] not in seen:
            merged.append(dict(orig))

    return merged


def apply_pdf_command(
    *,
    subject_code: str,
    command: str,
    current_items: list[dict[str, Any]],
    target_question_id: str | None = None,
    cfg: Settings | None = None,
) -> dict[str, Any]:
    """Apply a natural-language edit command using google-genai structured JSON output."""
    active = cfg or default_settings
    api_key = (active.gemini_api_key or "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env; /pdf/command requires Gemini.")

    if target_question_id:
        matches = [item for item in current_items if item["id"] == target_question_id]
        if not matches:
            raise LookupError(f"target_question_id '{target_question_id}' was not found in current_items.")
        items_for_llm = matches
        scope_note = (
            f"Edit ONLY question '{target_question_id}'. "
            "Return only that question in updated_items."
        )
    else:
        items_for_llm = current_items
        scope_note = (
            "Apply the instruction across the list as requested. "
            "Keep every untouched question completely unchanged. "
            "Include ALL question IDs in updated_items in their final desired order "
            "(reorder only if the user explicitly asks to reorder)."
        )

    compact_payload = [
        {
            "id": item["id"],
            "question": item["question"],
            "marks": item["marks"],
            "unit": item.get("unit"),
            "answer": item.get("exam_answer") or item["answer"],
            "simple_explanation": item.get("simple_explanation"),
            "citations": [
                {
                    "chunk_id": c.get("chunk_id", ""),
                    "page": c.get("page"),
                    "snippet": c.get("snippet", ""),
                }
                for c in (item.get("citations") or [])
            ],
        }
        for item in items_for_llm
    ]

    prompt = (
        "You are PaperGraph's PDF Study Sheet Editor.\n"
        f"Subject: {subject_code}\n"
        f"User Command: {command.strip()}\n"
        f"Scope Rule: {scope_note}\n\n"
        "Strict Rules:\n"
        "1. Do NOT invent facts outside the provided answers/citations.\n"
        "2. Preserve existing inline [chunk_id | p.X] citation tags whenever you retain the cited facts.\n"
        "3. Put the exam-ready answer in `answer` (do NOT put '### Simple Explanation' inside `answer`).\n"
        "4. Put any plain-English explanation in `simple_explanation` (or null if removed/not requested).\n"
        "5. Keep untouched questions verbatim.\n"
        "6. Write a concise 1-sentence `changes_summary`.\n\n"
        "Current Items (JSON):\n"
        f"{json.dumps(compact_payload, ensure_ascii=False, indent=2)}"
    )

    model_name = (active.gemini_model or "gemini-3.5-flash-lite").strip()
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_GeminiCommandOutput,
                temperature=0.2,
            ),
        )
    except Exception as exc:
        msg = str(exc)
        if api_key in msg:
            msg = msg.replace(api_key, "***")
        raise RuntimeError(f"Gemini command request failed: {msg}") from exc

    parsed = getattr(response, "parsed", None)
    if parsed is None:
        raw_text = (getattr(response, "text", None) or "").strip()
        if not raw_text:
            raise RuntimeError(f"Gemini returned an empty response for model '{model_name}'.")
        parsed = _GeminiCommandOutput.model_validate_json(raw_text)

    updated_items = _merge_preserving_grounding(
        original_items=current_items,
        returned_items=parsed.updated_items,
        target_question_id=target_question_id,
    )

    return {
        "updated_items": updated_items,
        "changes_summary": parsed.changes_summary.strip() or "Applied edit command and rebuilt PDF.",
        "provider_used": "gemini",
        "model_used": model_name,
    }
