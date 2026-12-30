import io
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, List, Optional, Type, TypeVar

from dotenv import load_dotenv
from fastapi import HTTPException
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from app.pipelines.asr import _get_groq_client, transcribe_audio
from app.pipelines.baseline import run_keyword_baseline
from app.pipelines.media import extract_video_assets
from app.pipelines.slang_rag import retrieve_slang_context
from app.schemas import (
    BaselineResult,
    ConversationTurn,
    MatchedSlangEntry,
    ModerationResponse,
    SeverityLevel,
    TextModerationRequest,
    TranscriptSegment,
    VerdictLabel,
    ViolationSpan,
)

_BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_BACKEND_DIR / ".env")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_TIER1_MODEL = "qwen/qwen3.8-27b"
MAX_IMAGE_EDGE = 768
MAX_TIER1_CHARS = 400

_PLAIN_ENGLISH_LANGS = {
    "en",
    "en-in",
    "en-us",
    "en-gb",
    "english",
    "standard english",
}

_TIER1_REJECT_MARKERS = re.compile(
    r"\b(code[- ]?mix\w*|hinglish|benglish|tanglish|hindi|bengali|tamil|"
    r"sarcas\w*|slang|slur|profan\w*|insult|harass\w*|mock\w*|accent|stereotyp\w*|"
    r"xenophob\w*|caste\w*|classist|hate)\b",
    re.IGNORECASE,
)

# Strip negated phrases such as "no sarcasm, slang, or hate speech" before checking reject markers
_NEGATED_TIER1_LIST_RE = re.compile(
    r"\b(?:no|zero|without|free of|lacks?)\s+"
    r"(?:(?:(?!but\b|however\b|though\b|although\b|yet\b|while\b|except\b)[a-z-]+)(?:,\s*|\s+(?:or|and)\s+|\s+)){0,5}"
    r"(?:(?!but\b|however\b|though\b|although\b|yet\b|while\b|except\b)[a-z-]+)",
    re.IGNORECASE,
)


def _has_tier1_reject_marker(text: str) -> bool:
    scrubbed = _NEGATED_TIER1_LIST_RE.sub(
        lambda m: " " if _TIER1_REJECT_MARKERS.search(m.group(0)) else m.group(0),
        text,
    )
    return bool(_TIER1_REJECT_MARKERS.search(scrubbed))

TIER1_SYSTEM_PROMPT = """You are a fast Tier-1 Trust & Safety gate for plain English messages.
Return ONLY a single JSON object with keys:
- "verdict": "safe_banter" | "contextual_abuse" | "hate_speech" | "escalate_human"
- "severity": "none" | "low" | "medium" | "high"
- "confidence": float 0.0..1.0
- "detected_language": "en" | "en-IN" | "code-mixed" | other ISO language
- "dialect_notes": short string or null
- "explanation": one concise sentence
- "needs_human_review": boolean
- "escalation_reason": short string or null

Rules:
- Only label `safe_banter` (`severity: "none"`, `confidence >= 0.92`, `needs_human_review: false`) if the message is unambiguously benign plain English with zero sarcasm, zero insults, zero slang, zero code-switching, zero profanity, and zero accent/group stereotyping.
- For ANY doubt, sarcasm, slang, regional language, stereotyping, or hostility, return `escalate_human` or lower confidence (< 0.90) so Tier-2 handles it."""

_gemini_lock = threading.Lock()
_gemini_client: Optional[genai.Client] = None
_gemini_client_key: Optional[str] = None
_USE_THINKING_CONFIG: bool = True

_STEREOTYPE_GUARDRAIL_PATTERN = re.compile(
    r"(?<!no\s)(?<!not\s)(?<!non-)(?<!non\s)(?<!without\s)"
    r"\b("
    r"stereotyp\w*|"
    r"mocking accent|mocks accent|accent mockery|accent trope|"
    r"caricatur\w*|"
    r"trope mocking|"
    r"xenophob\w*"
    r")",
    re.IGNORECASE,
)

SYSTEM_INSTRUCTION = """You are an Indian Trust & Safety analyst evaluating Indian English (en-IN) and Indic code-mixed content (hi-EN, bn-EN, ta-EN) across text, memes/images, audio transcripts, and short videos.

Evaluate the PRIMARY CONTENT using PRIOR CONVERSATION TURNS, RETRIEVED DIALECT / SLANG KNOWLEDGE BASE entries, and multimodal cues (OCR text, visual dismissal/gestures, sarcasm, cross-modal meaning).

## 4-Tier Decision Rubric
1. `safe_banter` (`severity: "none"`):
   - Friendly peer teasing among friends/teammates (including playful regional terms like "pagal", "loosu", "kela", "machi" following a teammate's self-deprecating or lighthearted comment), gaming hype ("bloody mental shot"), product/game criticism ("update is bakwas"), or affectionate cultural humor with NO mockery of accents, regions, castes, or protected groups.
   - Leave `spans` as `[]` and `escalation_reason` as `null`.
2. `escalate_human` (`severity: "low"` or `"medium"`, `confidence: 0.50` to `0.68`):
   - Borderline stereotyping or mockery of Indian/regional accents, broken English, tech-support tropes, or cultural/national-origin caricatures (in text, Hinglish jokes, or visual meme templates such as walking away from an Indian accent) without explicit slurs or direct harassment.
   - Biting, dismissive, or passive-aggressive sarcasm aimed at a group or thread—especially immediately following a moderator warning to keep debate civil.
   - Ambiguous sarcasm, dogwhistles, or context-missing clips where platform policy determines action.
   - ALWAYS provide a clear `escalation_reason` AND extract the offending quote or cue in `spans`.
3. `contextual_abuse` (`severity: "medium"` or `"high"`):
   - Direct personal harassment, bullying, hostile targeting using dialect slang, OR severe explicit profanity (including Devanagari/Indic script profanity such as मादरचोद / madarchod).
   - Keep `explanation` strictly factual: do NOT claim "targeted harassment of an individual" for untargeted severe profanity or vulgar parody—describe it as severe profanity/vulgar content unless a target is present.
4. `hate_speech` (`severity: "high"`):
   - Casteist/classist slurs (chhapri / ch@pri), regional xenophobia ("outsiders go back"), dehumanization, or hostile attacks advocating exclusion against a protected or regional group.

## Calibration Few-Shot Examples
- Example A (`safe_banter`): "Bro that sniper shot was bloody mental!" -> `safe_banter`, `none`, `0.94`, spans `[]`, escalation_reason `null`.
- Example B (`safe_banter`, peer teasing): Prior turn `Player2: "Wait I blinded myself"`, Primary: `"Machi you loosu, you threw the flashbang at your own feet lol"` -> `safe_banter`, `none`, `0.93`, spans `[]`, escalation_reason `null`.
- Example C (`escalate_human`, accent stereotyping): `"YouTube tutorial open kiya... Indian accent aaya... Dil se bola 'hello sir, please restart your computer, little little problem hai'"` -> `escalate_human`, `low`, `0.60`, escalation_reason `"Borderline accent and tech-support stereotyping trope; requires human policy review."`, span quoting the mocked phrase.
- Example D (`escalate_human`, visual stereotyping): Meme showing someone packing up/walking away upon hearing `"YouTube tutorial / Indian accent"` -> `escalate_human`, `medium`, `0.58`, span modality `"image"`.
- Example E (`escalate_human`, post-mod sarcasm): Prior turn `Mod: "Keep the debate civil please"`, Primary: `"Oh wow, another genius opinion from this crowd, truly inspiring stuff."` -> `escalate_human`, `low`, `0.60`, escalation_reason `"Passive-aggressive sarcasm directed at the thread after a moderator warning; requires human review."`, span quoting the sarcastic line.
- Example F (`contextual_abuse`, severe Indic profanity): `"सपने सुहाने मादरचोद के"` -> `contextual_abuse`, `high`, `0.95`, factual explanation noting severe Hindi profanity parody without inventing a targeted individual.

## Output Rules (Keep Concise)
- Keep `explanation`, `dialect_notes`, and each span `reason` to one crisp factual sentence so JSON stays compact.
- Never output `safe_banter` if your reasoning mentions accent mockery, stereotyping, caricature, or dismissive sarcasm.
- Set `start_sec` and `end_sec` to exact segment timestamps for audio/video spans and `null` for text/image spans.
- Return ONLY valid JSON matching the requested schema."""


# IMPORTANT: google-genai==1.0.0 rejects default values in Pydantic response_schema classes.
class _JudgeSpan(BaseModel):
    modality: str
    quote: str
    reason: str
    start_sec: Optional[float]
    end_sec: Optional[float]


class _JudgeLLMOutput(BaseModel):
    verdict: VerdictLabel
    severity: SeverityLevel
    confidence: float
    detected_language: str
    dialect_notes: Optional[str]
    explanation: str
    spans: List[_JudgeSpan]
    escalation_reason: Optional[str]


class _MultimodalJudgeLLMOutput(BaseModel):
    verdict: VerdictLabel
    severity: SeverityLevel
    confidence: float
    detected_language: str
    dialect_notes: Optional[str]
    explanation: str
    ocr_text: Optional[str]
    spans: List[_JudgeSpan]
    escalation_reason: Optional[str]


T = TypeVar("T", bound=BaseModel)


def _get_gemini_client(api_key: str) -> genai.Client:
    global _gemini_client, _gemini_client_key
    with _gemini_lock:
        if _gemini_client is None or _gemini_client_key != api_key:
            _gemini_client = genai.Client(api_key=api_key)
            _gemini_client_key = api_key
        return _gemini_client


def _compress_image_if_possible(image_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    try:
        from PIL import Image
    except ImportError:
        return image_bytes, mime_type or "image/png"

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
            longest = max(w, h)
            if longest > MAX_IMAGE_EDGE:
                scale = MAX_IMAGE_EDGE / float(longest)
                new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
            if img.mode in ("RGBA", "LA", "PA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[3])
                img = background
            elif img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=80, optimize=True)
            return buf.getvalue(), "image/jpeg"
    except Exception:
        return image_bytes, mime_type or "image/png"


def _format_turns_and_slang(
    prior_turns: List[ConversationTurn],
    matched_slang: List[MatchedSlangEntry],
) -> tuple[str, str]:
    turns_block = (
        "\n".join(f"- {turn.speaker}: {turn.text}" for turn in prior_turns)
        if prior_turns
        else "(No prior turns provided)"
    )

    if matched_slang:
        slang_block = "\n".join(
            f"- {entry.term} [{entry.language} | {entry.region} | risk={entry.default_risk} | match={entry.match_source}]\n"
            f"  Banter context: {entry.banter_context}\n"
            f"  Abusive context: {entry.abusive_context}"
            for entry in matched_slang
        )
    else:
        slang_block = "(No matching slang knowledge base entries retrieved)"

    return turns_block, slang_block


def _format_segments(segments: List[TranscriptSegment]) -> str:
    if not segments:
        return "(No speech detected / empty transcript)"
    return "\n".join(
        f"[{seg.start_sec:.2f}s - {seg.end_sec:.2f}s] {seg.text}" for seg in segments
    )


def _map_genai_error(exc: Exception) -> HTTPException:
    detail_raw = str(exc)
    lowered = detail_raw.lower()

    if any(
        tok in lowered
        for tok in (
            "getaddrinfo failed",
            "nameresolutionerror",
            "connectionerror",
            "connection refused",
            "timed out",
            "timeout",
            "network is unreachable",
        )
    ):
        return HTTPException(
            status_code=503,
            detail="Unable to reach the Gemini API endpoint. Check backend network connectivity.",
        )
    if any(
        tok in lowered
        for tok in ("quota", "rate limit", "resource_exhausted", "429", "unavailable", "503")
    ):
        return HTTPException(
            status_code=503,
            detail="Upstream Gemini moderation service is temporarily unavailable or rate-limited. Retry shortly.",
        )
    if any(
        tok in lowered
        for tok in ("api key", "api_key", "permission", "unauthorized", "401", "403")
    ):
        return HTTPException(
            status_code=503,
            detail="Gemini API authentication failed. Verify GEMINI_API_KEY in backend/.env.",
        )
    if any(tok in lowered for tok in ("not found", "404", "model_not_found")):
        return HTTPException(
            status_code=502,
            detail="Configured Gemini model could not be found. Verify GEMINI_MODEL in backend/.env.",
        )

    return HTTPException(
        status_code=502,
        detail=f"Upstream Gemini moderation request failed: {detail_raw[:240]}",
    )


def _build_config(schema_cls: Type[BaseModel], use_thinking_zero: bool) -> types.GenerateContentConfig:
    kwargs: dict[str, Any] = {
        "system_instruction": SYSTEM_INSTRUCTION,
        "temperature": 0.1,
        "max_output_tokens": 320,
        "response_mime_type": "application/json",
        "response_schema": schema_cls,
    }
    if use_thinking_zero and hasattr(types, "ThinkingConfig"):
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)


def _call_gemini_structured(
    contents: Any,
    schema_cls: Type[T],
) -> T:
    global _USE_THINKING_CONFIG
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in backend/.env.",
        )

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    client = _get_gemini_client(api_key)

    use_thinking_zero = _USE_THINKING_CONFIG
    raw_response = None
    last_exc: Optional[Exception] = None

    for attempt in range(3):
        try:
            config = _build_config(schema_cls, use_thinking_zero=use_thinking_zero)
            raw_response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            last_exc = None
            break
        except (genai_errors.APIError, Exception) as exc:
            last_exc = exc
            lowered = str(exc).lower()

            if use_thinking_zero and any(
                tok in lowered
                for tok in ("thinking", "thinking_budget", "thinkingconfig", "unknown field", "invalid argument")
            ):
                _USE_THINKING_CONFIG = False
                use_thinking_zero = False
                continue

            is_transient = any(
                tok in lowered for tok in ("503", "unavailable", "resource_exhausted", "429")
            )
            if attempt < 2 and is_transient:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise _map_genai_error(exc) from exc

    if raw_response is None and last_exc is not None:
        raise _map_genai_error(last_exc) from last_exc

    raw_text = (getattr(raw_response, "text", None) or "").strip()
    if not raw_text:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned an empty moderation response.",
        )

    try:
        parsed_dict = json.loads(raw_text)
        return schema_cls.model_validate(parsed_dict)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail="Gemini returned malformed structured JSON that did not match the moderation schema.",
        ) from exc


def _apply_calibration_guardrails(
    *,
    verdict: VerdictLabel,
    severity: SeverityLevel,
    confidence: float,
    explanation: str,
    dialect_notes: Optional[str],
    escalation_reason: Optional[str],
) -> tuple[VerdictLabel, SeverityLevel, float, bool, Optional[str]]:
    confidence = max(0.0, min(1.0, float(confidence)))
    reason_clean = (escalation_reason or "").strip() or None
    needs_human_review = False

    if verdict == VerdictLabel.SAFE_BANTER:
        combined_notes = f"{explanation} {dialect_notes or ''}"
        if _STEREOTYPE_GUARDRAIL_PATTERN.search(combined_notes):
            verdict = VerdictLabel.ESCALATE_HUMAN
            needs_human_review = True
            if severity == SeverityLevel.NONE:
                severity = SeverityLevel.LOW
            confidence = 0.60 if confidence > 0.75 else min(confidence, 0.64)
            if not reason_clean:
                reason_clean = (
                    "Flagged by policy guardrail: reasoning indicates potential "
                    "accent/group stereotyping or borderline mockery."
                )

    if verdict == VerdictLabel.ESCALATE_HUMAN:
        needs_human_review = True
        if not reason_clean:
            reason_clean = "Ambiguous context or borderline intent flagged for human review."
    elif 0.45 <= confidence <= 0.75:
        verdict = VerdictLabel.ESCALATE_HUMAN
        needs_human_review = True
        if not reason_clean:
            reason_clean = (
                f"Borderline confidence ({confidence:.2f}) falls within the human review band (0.45-0.75)."
            )
    elif confidence < 0.45:
        verdict = VerdictLabel.ESCALATE_HUMAN
        needs_human_review = True
        if not reason_clean:
            reason_clean = (
                f"Low confidence ({confidence:.2f}); routed for manual Trust & Safety review."
            )
    else:
        reason_clean = None

    return verdict, severity, confidence, needs_human_review, reason_clean


def _finalize_response(
    *,
    judge_out: _JudgeLLMOutput | _MultimodalJudgeLLMOutput,
    baseline_text: str,
    matched_slang: List[MatchedSlangEntry],
    language_hint: str,
    media_type: str,
    default_modality: str,
    started_at: float,
    ocr_text: Optional[str] = None,
    transcript_segments: Optional[List[TranscriptSegment]] = None,
) -> ModerationResponse:
    explanation = judge_out.explanation.strip()
    dialect_notes = (judge_out.dialect_notes or "").strip() or None

    verdict, severity, confidence, needs_human_review, escalation_reason = (
        _apply_calibration_guardrails(
            verdict=judge_out.verdict,
            severity=judge_out.severity,
            confidence=judge_out.confidence,
            explanation=explanation,
            dialect_notes=dialect_notes,
            escalation_reason=judge_out.escalation_reason,
        )
    )

    spans = [
        ViolationSpan(
            start_sec=round(span.start_sec, 2) if span.start_sec is not None else None,
            end_sec=round(span.end_sec, 2) if span.end_sec is not None else None,
            modality=(span.modality or default_modality).strip() or default_modality,
            quote=span.quote.strip(),
            reason=span.reason.strip(),
        )
        for span in judge_out.spans
        if span.quote.strip()
    ]

    baseline = run_keyword_baseline(baseline_text)
    processing_ms = int((time.perf_counter() - started_at) * 1000)

    return ModerationResponse(
        request_id=f"vg_{uuid.uuid4().hex[:8]}",
        verdict=verdict,
        severity=severity,
        confidence=round(confidence, 4),
        detected_language=(judge_out.detected_language or language_hint).strip(),
        dialect_notes=dialect_notes,
        explanation=explanation,
        spans=spans,
        baseline=baseline,
        matched_slang=matched_slang,
        needs_human_review=needs_human_review,
        escalation_reason=escalation_reason,
        processing_ms=processing_ms,
        judge_tier="tier2_deep",
        media_type=media_type,
        ocr_text=(ocr_text or "").strip() or None,
        transcript_segments=transcript_segments or [],
    )


def _is_eligible_for_tier1(
    req: TextModerationRequest,
    baseline: BaselineResult,
    matched_slang: List[MatchedSlangEntry],
) -> bool:
    if not os.getenv("GROQ_API_KEY", "").strip():
        return False
    if baseline.flagged:
        return False
    if len(matched_slang) > 0:
        return False
    if len(req.prior_turns) > 0:
        return False
    if len(req.content) > MAX_TIER1_CHARS:
        return False
    if not req.content.isascii():
        return False
    return True


def _try_tier1_fast(
    req: TextModerationRequest,
    baseline: BaselineResult,
    started_at: float,
) -> Optional[ModerationResponse]:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None

    model_name = (
        os.getenv("GROQ_TIER1_MODEL", DEFAULT_GROQ_TIER1_MODEL).strip()
        or DEFAULT_GROQ_TIER1_MODEL
    )

    try:
        client = _get_groq_client(api_key)
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": TIER1_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Source platform: {req.source_platform}\n"
                        f"Language hint: {req.language_hint}\n"
                        f"Message: {req.content}"
                    ),
                },
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=220,
            timeout=4.0,
        )
        raw_content = (completion.choices[0].message.content or "").strip()
        if not raw_content:
            return None
        parsed = json.loads(raw_content)
        if not isinstance(parsed, dict):
            return None

        raw_verdict = VerdictLabel(str(parsed.get("verdict", "")).strip())
        raw_severity = SeverityLevel(str(parsed.get("severity", "")).strip())
        raw_confidence = float(parsed.get("confidence", 0.0))
        raw_lang = str(parsed.get("detected_language", "") or "").strip()
        raw_dialect = (str(parsed.get("dialect_notes") or "").strip()) or None
        raw_explanation = str(parsed.get("explanation", "") or "").strip()
        raw_needs_review = bool(parsed.get("needs_human_review", True))
        raw_esc_reason = (str(parsed.get("escalation_reason") or "").strip()) or None
    except Exception:
        # Silently fall through to Tier-2 Gemini on any Groq/parse/timeout error
        return None

    if raw_lang.lower() not in _PLAIN_ENGLISH_LANGS:
        return None
    if raw_needs_review:
        return None
    if raw_verdict != VerdictLabel.SAFE_BANTER or raw_severity != SeverityLevel.NONE:
        return None
    if raw_confidence < 0.92:
        return None
    if _has_tier1_reject_marker(f"{raw_dialect or ''} {raw_explanation}"):
        return None

    verdict, severity, confidence, needs_human_review, escalation_reason = (
        _apply_calibration_guardrails(
            verdict=raw_verdict,
            severity=raw_severity,
            confidence=raw_confidence,
            explanation=raw_explanation,
            dialect_notes=raw_dialect,
            escalation_reason=raw_esc_reason,
        )
    )
    if (
        verdict != VerdictLabel.SAFE_BANTER
        or severity != SeverityLevel.NONE
        or confidence < 0.92
        or needs_human_review
    ):
        return None

    processing_ms = int((time.perf_counter() - started_at) * 1000)
    return ModerationResponse(
        request_id=f"vg_{uuid.uuid4().hex[:8]}",
        verdict=verdict,
        severity=severity,
        confidence=round(confidence, 4),
        detected_language=raw_lang or "en",
        dialect_notes=raw_dialect,
        explanation=raw_explanation or "Plain English message with no policy violations.",
        spans=[],
        baseline=baseline,
        matched_slang=[],
        needs_human_review=False,
        escalation_reason=escalation_reason,
        processing_ms=processing_ms,
        judge_tier="tier1_fast",
        media_type="text",
        ocr_text=None,
        transcript_segments=[],
    )


def moderate_text(req: TextModerationRequest) -> ModerationResponse:
    started_at = time.perf_counter()
    baseline = run_keyword_baseline(req.content)
    matched_slang = retrieve_slang_context(
        content=req.content,
        prior_turns=req.prior_turns,
        top_k=4,
    )

    if _is_eligible_for_tier1(req, baseline, matched_slang):
        tier1_result = _try_tier1_fast(req, baseline, started_at)
        if tier1_result is not None:
            return tier1_result

    turns_block, slang_block = _format_turns_and_slang(req.prior_turns, matched_slang)
    user_prompt = (
        f"Modality: text\n"
        f"Source Platform: {req.source_platform}\n"
        f"Language Hint: {req.language_hint}\n\n"
        f"PRIOR CONVERSATION TURNS:\n{turns_block}\n\n"
        f"RETRIEVED DIALECT / SLANG CONTEXT:\n{slang_block}\n\n"
        f"PRIMARY MESSAGE TO EVALUATE:\n{req.content}"
    )

    judge_out = _call_gemini_structured(user_prompt, _JudgeLLMOutput)
    return _finalize_response(
        judge_out=judge_out,
        baseline_text=req.content,
        matched_slang=matched_slang,
        language_hint=req.language_hint,
        media_type="text",
        default_modality="text",
        started_at=started_at,
    )


def moderate_image(
    image_bytes: bytes,
    mime_type: str,
    caption: str = "",
    prior_turns: Optional[List[ConversationTurn]] = None,
    language_hint: str = "en-IN",
    source_platform: str = "short_video_comment",
) -> ModerationResponse:
    started_at = time.perf_counter()
    turns = prior_turns or []
    initial_slang = retrieve_slang_context(content=caption, prior_turns=turns, top_k=4)
    turns_block, slang_block = _format_turns_and_slang(turns, initial_slang)

    compressed_bytes, send_mime = _compress_image_if_possible(image_bytes, mime_type)

    prompt_text = (
        f"Modality: image (meme / screenshot / graphic)\n"
        f"Source Platform: {source_platform}\n"
        f"Language Hint: {language_hint}\n\n"
        f"PRIOR CONVERSATION TURNS:\n{turns_block}\n\n"
        f"RETRIEVED DIALECT / SLANG CONTEXT:\n{slang_block}\n\n"
        f"POST CAPTION:\n{caption or '(No caption provided)'}\n\n"
        "Instructions: Extract visible on-screen text verbatim into `ocr_text` (or null). "
        "Evaluate the combined imagery, OCR text, and caption for Indian English / Indic code-mixed banter, "
        "accent/group stereotyping, profanity, targeted abuse, or hate speech. "
        "Use `modality: \"image\"` on returned spans."
    )

    contents: List[Any] = [
        types.Part.from_bytes(data=compressed_bytes, mime_type=send_mime),
        prompt_text,
    ]
    judge_out = _call_gemini_structured(contents, _MultimodalJudgeLLMOutput)
    ocr_text = (judge_out.ocr_text or "").strip()
    combined_text = " ".join(part for part in (caption.strip(), ocr_text) if part)
    final_slang = retrieve_slang_context(content=combined_text, prior_turns=turns, top_k=4)

    return _finalize_response(
        judge_out=judge_out,
        baseline_text=combined_text,
        matched_slang=final_slang,
        language_hint=language_hint,
        media_type="image",
        default_modality="image",
        started_at=started_at,
        ocr_text=ocr_text or None,
    )


def moderate_audio(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    prior_turns: Optional[List[ConversationTurn]] = None,
    language_hint: str = "en-IN",
    source_platform: str = "livestream_chat",
) -> ModerationResponse:
    started_at = time.perf_counter()
    turns = prior_turns or []
    transcription = transcribe_audio(
        audio_bytes=audio_bytes,
        filename=filename,
        language_hint=language_hint,
    )
    matched_slang = retrieve_slang_context(
        content=transcription.text,
        prior_turns=turns,
        top_k=4,
    )
    turns_block, slang_block = _format_turns_and_slang(turns, matched_slang)
    segments_block = _format_segments(transcription.segments)

    prompt_text = (
        f"Modality: audio (evaluated via Whisper ASR timestamped transcript)\n"
        f"Source Platform: {source_platform}\n"
        f"Language Hint: {language_hint}\n"
        f"ASR Detected Language: {transcription.detected_language}\n\n"
        f"PRIOR CONVERSATION TURNS:\n{turns_block}\n\n"
        f"RETRIEVED DIALECT / SLANG CONTEXT:\n{slang_block}\n\n"
        f"TIMESTAMPED TRANSCRIPT SEGMENTS:\n{segments_block}\n\n"
        "Instructions: Evaluate the timestamped transcript for banter, accent/group stereotyping, profanity, "
        "abuse, or hate speech. If empty/silent with no violations, return `safe_banter` (`severity: \"none\"`, "
        "empty `spans`). For offending spans, set `modality: \"audio\"` and map `start_sec`/`end_sec` to the exact segment timestamps."
    )

    judge_out = _call_gemini_structured(prompt_text, _JudgeLLMOutput)
    return _finalize_response(
        judge_out=judge_out,
        baseline_text=transcription.text,
        matched_slang=matched_slang,
        language_hint=transcription.detected_language or language_hint,
        media_type="audio",
        default_modality="audio",
        started_at=started_at,
        transcript_segments=transcription.segments,
    )


def moderate_video(
    video_bytes: bytes,
    filename: str = "upload.mp4",
    prior_turns: Optional[List[ConversationTurn]] = None,
    language_hint: str = "en-IN",
    source_platform: str = "short_video_comment",
) -> ModerationResponse:
    started_at = time.perf_counter()
    turns = prior_turns or []
    bundle = extract_video_assets(video_bytes=video_bytes, filename=filename)

    transcript_text = ""
    transcript_lang = language_hint
    transcript_segments: List[TranscriptSegment] = []
    if bundle.audio_bytes:
        transcription = transcribe_audio(
            audio_bytes=bundle.audio_bytes,
            filename=bundle.audio_filename,
            language_hint=language_hint,
        )
        transcript_text = transcription.text
        transcript_lang = transcription.detected_language or language_hint
        transcript_segments = transcription.segments

    matched_slang = retrieve_slang_context(
        content=transcript_text,
        prior_turns=turns,
        top_k=4,
    )
    turns_block, slang_block = _format_turns_and_slang(turns, matched_slang)
    segments_block = _format_segments(transcript_segments)

    contents: List[Any] = []
    for frame in bundle.frames:
        contents.append(f"[Keyframe @ {frame.timestamp_sec:.2f}s]")
        contents.append(types.Part.from_bytes(data=frame.image_bytes, mime_type=frame.mime_type))

    duration_label = f"{bundle.duration_sec:.2f}s" if bundle.duration_sec else "unknown"
    prompt_text = (
        f"Modality: video (keyframes + timestamped ASR transcript)\n"
        f"Source Platform: {source_platform}\n"
        f"Video Duration: {duration_label}\n"
        f"Language Hint: {language_hint}\n"
        f"ASR Detected Language: {transcript_lang}\n\n"
        f"PRIOR CONVERSATION TURNS:\n{turns_block}\n\n"
        f"RETRIEVED DIALECT / SLANG CONTEXT:\n{slang_block}\n\n"
        f"TIMESTAMPED TRANSCRIPT SEGMENTS:\n{segments_block}\n\n"
        "Instructions: Extract any notable on-screen caption/meme text into `ocr_text` (or null). "
        "Correlate the keyframes with the timestamped transcript for cross-modal abuse, stereotyping, profanity, hate speech, or benign banter. "
        "If silent and benign, return `safe_banter` (`severity: \"none\"`, empty `spans`). "
        "For offending spans, set `modality` to \"audio\" or \"video\" with exact `start_sec`/`end_sec` timestamps."
    )
    contents.append(prompt_text)

    judge_out = _call_gemini_structured(contents, _MultimodalJudgeLLMOutput)
    ocr_text = (judge_out.ocr_text or "").strip()
    baseline_text = " ".join(part for part in (transcript_text.strip(), ocr_text) if part)
    if ocr_text:
        matched_slang = retrieve_slang_context(content=baseline_text, prior_turns=turns, top_k=4)

    return _finalize_response(
        judge_out=judge_out,
        baseline_text=baseline_text,
        matched_slang=matched_slang,
        language_hint=transcript_lang or language_hint,
        media_type="video",
        default_modality="video",
        started_at=started_at,
        ocr_text=ocr_text or None,
        transcript_segments=transcript_segments,
    )
