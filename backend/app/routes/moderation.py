import json
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.core.db import ModerationRecord, get_db
from app.pipelines.judge import (
    moderate_audio,
    moderate_image,
    moderate_text,
    moderate_video,
)
from app.pipelines.slang_rag import add_slang_entry, list_slang_entries
from app.schemas import (
    ConversationTurn,
    EvalPreset,
    ModerationHistoryItem,
    ModerationResponse,
    SeverityLevel,
    SlangEntry,
    SlangEntryCreate,
    TextModerationRequest,
    VerdictLabel,
)

router = APIRouter(prefix="/api/v1", tags=["moderation"])

EVAL_SUITE_PATH = Path(__file__).resolve().parents[2] / "data" / "eval_suite.json"
MAX_MEDIA_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


def persist_moderation_record(
    *,
    db: Session,
    result: ModerationResponse,
    content: str,
    prior_turns: List[ConversationTurn],
    language_hint: str,
    source_platform: str,
) -> None:
    review_status = "pending" if result.needs_human_review else "auto_resolved"
    record = ModerationRecord(
        request_id=result.request_id,
        source_platform=source_platform,
        language_hint=language_hint,
        content=content,
        prior_turns_json=json.dumps([t.model_dump() for t in prior_turns], ensure_ascii=False),
        response_json=result.model_dump_json(),
        verdict=result.verdict.value,
        severity=result.severity.value,
        confidence=result.confidence,
        needs_human_review=result.needs_human_review,
        review_status=review_status,
        reviewer_note=None,
        processing_ms=result.processing_ms,
        media_type=result.media_type,
    )
    db.add(record)
    db.commit()


def record_to_history_item(row: ModerationRecord) -> ModerationHistoryItem:
    prior_turns_raw = json.loads(row.prior_turns_json) if row.prior_turns_json else []
    response_obj = ModerationResponse.model_validate_json(row.response_json)
    return ModerationHistoryItem(
        request_id=row.request_id,
        created_at=row.created_at.isoformat(),
        source_platform=row.source_platform,
        language_hint=row.language_hint,
        content=row.content,
        prior_turns=[ConversationTurn.model_validate(t) for t in prior_turns_raw],
        verdict=VerdictLabel(row.verdict),
        severity=SeverityLevel(row.severity),
        confidence=row.confidence,
        needs_human_review=row.needs_human_review,
        review_status=row.review_status,
        reviewer_note=row.reviewer_note,
        processing_ms=int(getattr(row, "processing_ms", 0) or response_obj.processing_ms or 0),
        media_type=str(getattr(row, "media_type", "text") or response_obj.media_type or "text"),
        response=response_obj,
    )


@router.post("/moderate/text", response_model=ModerationResponse)
def moderate_text_endpoint(
    payload: TextModerationRequest,
    db: Session = Depends(get_db),
) -> ModerationResponse:
    result = moderate_text(payload)
    persist_moderation_record(
        db=db,
        result=result,
        content=payload.content,
        prior_turns=payload.prior_turns,
        language_hint=payload.language_hint,
        source_platform=payload.source_platform,
    )
    return result


@router.post("/moderate/media", response_model=ModerationResponse)
async def moderate_media_endpoint(
    file: UploadFile = File(...),
    media_type: Literal["image", "audio", "video"] = Form(...),
    caption: str = Form(default=""),
    prior_turns_json: str = Form(default="[]"),
    language_hint: str = Form(default="en-IN"),
    source_platform: str = Form(default="short_video_comment"),
    db: Session = Depends(get_db),
) -> ModerationResponse:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_MEDIA_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the 25 MB limit.")

    try:
        parsed_turns_raw = json.loads(prior_turns_json or "[]")
        if not isinstance(parsed_turns_raw, list):
            raise ValueError("prior_turns_json must be a JSON array.")
        prior_turns = [ConversationTurn.model_validate(t) for t in parsed_turns_raw]
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid prior_turns_json payload: {exc}",
        ) from exc

    filename = file.filename or f"upload.{media_type}"

    if media_type == "image":
        mime_type = file.content_type or "image/png"
        if not mime_type.startswith("image/"):
            raise HTTPException(status_code=400, detail="Uploaded file does not have an image MIME type.")
        result = moderate_image(
            image_bytes=raw_bytes,
            mime_type=mime_type,
            caption=caption,
            prior_turns=prior_turns,
            language_hint=language_hint,
            source_platform=source_platform,
        )
        content_summary = (
            caption.strip()
            or result.ocr_text
            or f"[Image: {filename}]"
        )
    elif media_type == "audio":
        result = moderate_audio(
            audio_bytes=raw_bytes,
            filename=filename,
            prior_turns=prior_turns,
            language_hint=language_hint,
            source_platform=source_platform,
        )
        transcript_join = " ".join(seg.text for seg in result.transcript_segments).strip()
        content_summary = transcript_join or f"[Audio: {filename}]"
    else:
        result = moderate_video(
            video_bytes=raw_bytes,
            filename=filename,
            prior_turns=prior_turns,
            language_hint=language_hint,
            source_platform=source_platform,
        )
        transcript_join = " ".join(seg.text for seg in result.transcript_segments).strip()
        content_summary = transcript_join or result.ocr_text or f"[Video: {filename}]"

    persist_moderation_record(
        db=db,
        result=result,
        content=content_summary,
        prior_turns=prior_turns,
        language_hint=language_hint,
        source_platform=source_platform,
    )
    return result


@router.get("/presets", response_model=List[EvalPreset])
def get_presets() -> List[EvalPreset]:
    if not EVAL_SUITE_PATH.exists():
        raise HTTPException(status_code=404, detail="Evaluation suite file not found.")
    with EVAL_SUITE_PATH.open("r", encoding="utf-8") as f:
        items = json.load(f)
    return [EvalPreset.model_validate(item) for item in items]


@router.get("/history", response_model=List[ModerationHistoryItem])
def get_history(
    limit: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
) -> List[ModerationHistoryItem]:
    rows = (
        db.query(ModerationRecord)
        .order_by(desc(ModerationRecord.created_at))
        .limit(limit)
        .all()
    )
    return [record_to_history_item(row) for row in rows]


@router.get("/slang", response_model=List[SlangEntry])
def get_slang_entries() -> List[SlangEntry]:
    return list_slang_entries()


@router.post("/slang", response_model=SlangEntry, status_code=status.HTTP_201_CREATED)
def create_slang_entry(payload: SlangEntryCreate) -> SlangEntry:
    try:
        return add_slang_entry(payload)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
