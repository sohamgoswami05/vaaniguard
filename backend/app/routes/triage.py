from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.core.db import ModerationRecord, get_db
from app.pipelines.slang_rag import add_slang_entry
from app.routes.moderation import record_to_history_item
from app.schemas import (
    ModerationHistoryItem,
    SlangEntry,
    TriageResolveRequest,
    TriageResolveResponse,
)

router = APIRouter(prefix="/api/v1", tags=["triage"])

ALLOWED_STATUS_FILTERS = {"pending", "approved_safe", "confirmed_violation", "auto_resolved", "all"}


@router.get("/triage", response_model=List[ModerationHistoryItem])
def list_triage_items(
    status: str = Query(default="pending"),
    limit: int = Query(default=100, ge=1, le=200),
    db: Session = Depends(get_db),
) -> List[ModerationHistoryItem]:
    status_norm = status.strip().lower()
    if status_norm not in ALLOWED_STATUS_FILTERS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid status filter '{status}'. Allowed: {sorted(ALLOWED_STATUS_FILTERS)}",
        )

    query = db.query(ModerationRecord)
    if status_norm == "all":
        query = query.filter(
            (ModerationRecord.needs_human_review.is_(True))
            | (ModerationRecord.review_status.in_(["pending", "approved_safe", "confirmed_violation"]))
        )
    else:
        query = query.filter(ModerationRecord.review_status == status_norm)

    rows = query.order_by(desc(ModerationRecord.created_at)).limit(limit).all()
    return [record_to_history_item(row) for row in rows]


@router.post("/triage/{request_id}/resolve", response_model=TriageResolveResponse)
def resolve_triage_item(
    request_id: str,
    payload: TriageResolveRequest,
    db: Session = Depends(get_db),
) -> TriageResolveResponse:
    record = db.get(ModerationRecord, request_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Moderation record '{request_id}' not found.")

    added_slang: Optional[SlangEntry] = None
    if payload.new_slang is not None:
        try:
            added_slang = add_slang_entry(payload.new_slang)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    record.review_status = payload.decision
    record.reviewer_note = (payload.reviewer_note or "").strip() or None
    db.commit()
    db.refresh(record)

    return TriageResolveResponse(
        request_id=record.request_id,
        review_status=record.review_status,
        reviewer_note=record.reviewer_note,
        added_slang=added_slang,
    )
