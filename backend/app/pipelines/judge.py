import json
import mimetypes
import os
import time
import uuid
from pathlib import Path
from typing import Any, List, Optional, Sequence, Type, TypeVar

from dotenv import load_dotenv
from fastapi import HTTPException
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from app.pipelines.asr import transcribe_audio
from app.pipelines.baseline import run_keyword_baseline
from app.pipelines.media import extract_video_assets
from app.pipelines.slang_rag import retrieve_slang_context
from app.schemas import (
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
MAX_INLINE_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB inline audio limit for Gemini

SYSTEM_INSTRUCTION = """You are an Indian Trust & Safety analyst evaluating Indian English (en-IN) and Indic code-mixed content (hi-EN, bn-EN, ta-EN) across text, memes/images, audio clips, and short videos.

Your task:
1. Evaluate the PRIMARY CONTENT in light of any PRIOR CONVERSATION TURNS, RETRIEVED DIALECT / SLANG KNOWLEDGE BASE entries, and multimodal cues (OCR text, visual context, sarcasm, vocal tone, cross-modal combinations).
2. Distinguish carefully between:
   - `safe_banter`: benign regional banter, gaming hype, affectionate teasing among peers, intensifiers (e.g., "bloody mental" praising a clutch play), or legitimate product/game/content criticism (e.g., "this update is total bakwas").
   - `contextual_abuse`: targeted personal harassment, hostility, silencing, bullying, or ableist insults aimed at an individual or creator.
   - `hate_speech`: casteist, classist, communal, regional, or xenophobic slurs and exclusionary attacks targeting protected or regional groups (including obfuscated slurs such as "ch@pri", "bl**dy", "f@ttu", or dog-whistles like "outsiders go back").
   - `escalate_human`: ambiguous sarcasm, passive-aggressive jabs, coded memes/clips without enough context, or borderline cases where intent cannot be verified confidently.
3. Uncertainty calibration:
   - Output an honest `confidence` score between 0.0 and 1.0.
   - If the case is ambiguous sarcasm or borderline (confidence between 0.45 and 0.75 inclusive), you MUST select `escalate_human` and provide a concise `escalation_reason`.
4. Evidence extraction:
   - For abusive, hateful, or escalated verdicts, return exact offending quotes/descriptions inside `spans` with the correct `modality` ("text" | "image" | "audio" | "video"), concise `reason`, and exact `start_sec`/`end_sec` timestamps whenever evaluating timestamped audio or video.
   - For `safe_banter`, leave `spans` as an empty list `[]`.
   - For text-only inputs, set `start_sec` and `end_sec` to `null`.
5. Keep `explanation` and `dialect_notes` concise, factual, and operational (no filler).
6. Return ONLY valid JSON matching the requested schema."""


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
        detail="Upstream Gemini moderation request failed. Check backend connectivity and model configuration.",
    )


def _call_gemini_structured(
    contents: Any,
    schema_cls: Type[T],
) -> T:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is not configured in backend/.env.",
        )

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL

    raw_response = None
    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            client = genai.Client(api_key=api_key)
            raw_response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.1,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                ),
            )
            last_exc = None
            break
        except (genai_errors.APIError, Exception) as exc:
            last_exc = exc
            lowered = str(exc).lower()
            is_transient = any(
                tok in lowered for tok in ("503", "unavailable", "resource_exhausted", "429")
            )
            if attempt == 0 and is_transient:
                time.sleep(1.5)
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
    confidence = max(0.0, min(1.0, float(judge_out.confidence)))
    verdict = judge_out.verdict
    severity = judge_out.severity
    escalation_reason = (judge_out.escalation_reason or "").strip() or None
    needs_human_review = False

    if verdict == VerdictLabel.ESCALATE_HUMAN:
        needs_human_review = True
        if not escalation_reason:
            escalation_reason = "Ambiguous context or borderline intent flagged for human review."
    elif 0.45 <= confidence <= 0.75:
        verdict = VerdictLabel.ESCALATE_HUMAN
        needs_human_review = True
        if not escalation_reason:
            escalation_reason = (
                f"Borderline confidence ({confidence:.2f}) falls within the human review band (0.45-0.75)."
            )
    elif confidence < 0.45:
        verdict = VerdictLabel.ESCALATE_HUMAN
        needs_human_review = True
        if not escalation_reason:
            escalation_reason = (
                f"Low confidence ({confidence:.2f}); routed for manual Trust & Safety review."
            )
    else:
        escalation_reason = None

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
        dialect_notes=(judge_out.dialect_notes or "").strip() or None,
        explanation=judge_out.explanation.strip(),
        spans=spans,
        baseline=baseline,
        matched_slang=matched_slang,
        needs_human_review=needs_human_review,
        escalation_reason=escalation_reason,
        processing_ms=processing_ms,
        media_type=media_type,
        ocr_text=(ocr_text or "").strip() or None,
        transcript_segments=transcript_segments or [],
    )


def moderate_text(req: TextModerationRequest) -> ModerationResponse:
    started_at = time.perf_counter()
    matched_slang = retrieve_slang_context(
        content=req.content,
        prior_turns=req.prior_turns,
        top_k=4,
    )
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

    prompt_text = (
        f"Modality: image (meme / screenshot / graphic)\n"
        f"Source Platform: {source_platform}\n"
        f"Language Hint: {language_hint}\n\n"
        f"PRIOR CONVERSATION TURNS:\n{turns_block}\n\n"
        f"RETRIEVED DIALECT / SLANG CONTEXT:\n{slang_block}\n\n"
        f"POST CAPTION:\n{caption or '(No caption provided)'}\n\n"
        "Instructions: Extract all visible on-screen text verbatim into `ocr_text` (or null if no text). "
        "Evaluate the combined meaning of the visual imagery, facial expressions/gestures, OCR text, and caption "
        "for Indian English / Indic code-mixed banter, targeted harassment, coded slurs, or hate speech. "
        "Use `modality: \"image\"` on returned spans."
    )

    contents: List[Any] = [
        types.Part.from_bytes(data=image_bytes, mime_type=mime_type or "image/png"),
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


def _guess_audio_mime(filename: str) -> str:
    ext = Path(filename or "audio.wav").suffix.lower()
    mapping = {
        ".wav": "audio/wav",
        ".mp3": "audio/mp3",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".webm": "audio/webm",
        ".flac": "audio/flac",
    }
    if ext in mapping:
        return mapping[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "audio/wav"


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
        f"Modality: audio\n"
        f"Source Platform: {source_platform}\n"
        f"Language Hint: {language_hint}\n"
        f"ASR Detected Language: {transcription.detected_language}\n\n"
        f"PRIOR CONVERSATION TURNS:\n{turns_block}\n\n"
        f"RETRIEVED DIALECT / SLANG CONTEXT:\n{slang_block}\n\n"
        f"TIMESTAMPED TRANSCRIPT SEGMENTS:\n{segments_block}\n\n"
        "Instructions: Listen to vocal tone, sarcasm, shouting, and hostility alongside the timestamped transcript. "
        "For offending spans, set `modality: \"audio\"` and provide exact `start_sec` and `end_sec` matching the segments."
    )

    contents: List[Any] = []
    if audio_bytes and len(audio_bytes) <= MAX_INLINE_AUDIO_BYTES:
        contents.append(
            types.Part.from_bytes(data=audio_bytes, mime_type=_guess_audio_mime(filename))
        )
    contents.append(prompt_text)

    judge_out = _call_gemini_structured(contents, _JudgeLLMOutput)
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
        "Correlate visual frames with the spoken transcript to detect cross-modal abuse, hate speech, sarcasm, or safe gaming/comedy banter. "
        "For offending spans, set `modality` to \"audio\" or \"video\" and provide exact `start_sec` and `end_sec` timestamps."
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
