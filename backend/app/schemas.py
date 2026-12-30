from enum import Enum
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class VerdictLabel(str, Enum):
    SAFE_BANTER = "safe_banter"
    CONTEXTUAL_ABUSE = "contextual_abuse"
    HATE_SPEECH = "hate_speech"
    ESCALATE_HUMAN = "escalate_human"


class SeverityLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class ConversationTurn(BaseModel):
    speaker: str
    text: str
    timestamp_sec: Optional[float] = None


class TranscriptSegment(BaseModel):
    start_sec: float
    end_sec: float
    text: str


class ViolationSpan(BaseModel):
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    modality: str = Field(description="text | audio | image | video")
    quote: str
    reason: str


class BaselineResult(BaseModel):
    flagged: bool
    matched_terms: List[str] = Field(default_factory=list)
    verdict: str = Field(description="flagged | clean")


class SlangEntry(BaseModel):
    id: str
    term: str
    variants: List[str] = Field(default_factory=list)
    language: str
    region: str
    literal_meaning: str
    banter_context: str
    abusive_context: str
    default_risk: str


class SlangEntryCreate(BaseModel):
    term: str = Field(min_length=1, max_length=100)
    variants: List[str] = Field(default_factory=list)
    language: str = Field(min_length=2, max_length=32)
    region: str = Field(min_length=1, max_length=100)
    literal_meaning: str = Field(min_length=1, max_length=300)
    banter_context: str = Field(min_length=1, max_length=500)
    abusive_context: str = Field(min_length=1, max_length=500)
    default_risk: str = Field(default="context_dependent", max_length=32)


class MatchedSlangEntry(BaseModel):
    id: str
    term: str
    language: str
    region: str
    banter_context: str
    abusive_context: str
    default_risk: str
    match_source: str = Field(description="direct | variant | bm25 | hybrid")
    score: float


class TextModerationRequest(BaseModel):
    content: str = Field(min_length=1, description="Primary message or comment to evaluate")
    prior_turns: List[ConversationTurn] = Field(default_factory=list)
    language_hint: str = Field(default="en-IN", description="e.g., en-IN, hi-EN, bn-EN, ta-EN")
    source_platform: str = Field(default="livestream_chat")


class ModerationResponse(BaseModel):
    request_id: str
    verdict: VerdictLabel
    severity: SeverityLevel
    confidence: float = Field(ge=0.0, le=1.0)
    detected_language: str
    dialect_notes: Optional[str] = None
    explanation: str
    spans: List[ViolationSpan] = Field(default_factory=list)
    baseline: BaselineResult
    matched_slang: List[MatchedSlangEntry] = Field(default_factory=list)
    needs_human_review: bool
    escalation_reason: Optional[str] = None
    processing_ms: int = 0
    judge_tier: Literal["tier1_fast", "tier2_deep"] = "tier2_deep"
    media_type: str = Field(default="text", description="text | image | audio | video")
    ocr_text: Optional[str] = None
    transcript_segments: List[TranscriptSegment] = Field(default_factory=list)


class EvalPreset(BaseModel):
    id: str
    language: str
    expected_verdict: VerdictLabel
    content: str
    prior_turns: List[ConversationTurn] = Field(default_factory=list)
    notes: str


class ModerationHistoryItem(BaseModel):
    request_id: str
    created_at: str
    source_platform: str
    language_hint: str
    content: str
    prior_turns: List[ConversationTurn] = Field(default_factory=list)
    verdict: VerdictLabel
    severity: SeverityLevel
    confidence: float
    needs_human_review: bool
    review_status: str
    reviewer_note: Optional[str] = None
    processing_ms: int = 0
    media_type: str = "text"
    response: ModerationResponse


class TriageResolveRequest(BaseModel):
    decision: Literal["approved_safe", "confirmed_violation"]
    reviewer_note: Optional[str] = None
    new_slang: Optional[SlangEntryCreate] = None


class TriageResolveResponse(BaseModel):
    request_id: str
    review_status: str
    reviewer_note: Optional[str] = None
    added_slang: Optional[SlangEntry] = None


class DialectBreakdown(BaseModel):
    language: str
    total: int
    vaaniguard_correct: int
    baseline_correct: int
    vaaniguard_accuracy: float
    baseline_accuracy: float


class BenchmarkCaseResult(BaseModel):
    id: str
    language: str
    content: str
    notes: str
    expected_verdict: VerdictLabel
    baseline_verdict: str
    baseline_matched_terms: List[str] = Field(default_factory=list)
    baseline_correct: bool
    vaaniguard_verdict: Optional[VerdictLabel] = None
    vaaniguard_confidence: Optional[float] = None
    vaaniguard_correct: bool
    judge_tier: Optional[Literal["tier1_fast", "tier2_deep"]] = None
    processing_ms: int = 0
    error: Optional[str] = None


class BenchmarkReport(BaseModel):
    run_at: str
    total_cases: int
    evaluated_cases: int
    vaaniguard_accuracy: float
    baseline_accuracy: float
    vaaniguard_fp_rate: float
    baseline_fp_rate: float
    vaaniguard_coded_abuse_recall: float
    baseline_coded_abuse_recall: float
    avg_processing_ms: float
    per_dialect: List[DialectBreakdown] = Field(default_factory=list)
    cases: List[BenchmarkCaseResult] = Field(default_factory=list)


class MetricsSummaryResponse(BaseModel):
    total_moderated: int
    avg_processing_ms: float
    escalation_rate: float
    pending_review_count: int
    active_dialect_entries: int
    verdict_distribution: Dict[str, int] = Field(default_factory=dict)
    dialect_counts: Dict[str, int] = Field(default_factory=dict)
    last_benchmark: Optional[BenchmarkReport] = None
