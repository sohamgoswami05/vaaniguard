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

_STEREOTYPE_GUARDRAIL_MARKERS = (
    "stereotyp",
    "mocking accent",
    "mocks accent",
    "accent mockery",
    "caricature",
    "trope mocking",
    "dismissive",
    "borderline",
    "xenophob",
    "derogatory",
)

SYSTEM_INSTRUCTION = """You are an Indian Trust & Safety analyst evaluating Indian English (en-IN) and Indic code-mixed content (hi-EN, bn-EN, ta-EN) across text, memes/images, audio clips, and short videos.

Evaluate the PRIMARY CONTENT in light of any PRIOR CONVERSATION TURNS, RETRIEVED DIALECT / SLANG KNOWLEDGE BASE entries, and multimodal cues (OCR text, visual gestures/dismissal, sarcasm, vocal tone, cross-modal meaning).

## 4-Tier Decision Rubric
1. `safe_banter` (`severity: "none"`):
   - Friendly peer teasing, gaming hype ("bloody mental shot", "arre pagal"), product/game criticism ("update is bakwas"), or genuinely affectionate cultural humor with NO mockery, dismissal, or stereotyping of accents, regions, castes, or protected groups.
   - Leave `spans` as `[]` and `escalation_reason` as `null`.
2. `escalate_human` (`severity: "low"` or `"medium"`, `confidence: 0.50` to `0.68`):
   - Borderline stereotyping or mockery of Indian/regional accents, broken English, tech-support tropes, or cultural/national-origin caricatures (in text, Hinglish jokes, or visual meme templates such as walking away from an Indian accent) when posted standalone without explicit slurs or direct harassment.
   - Ambiguous sarcasm, passive-aggressive jabs, dogwhistles, or context-missing clips where platform policy determines whether content stays up.
   - ALWAYS provide a clear `escalation_reason` AND extract the offending quote or visual cue in `spans` (do NOT leave `spans` empty when stereotyping or mockery cues exist).
3. `contextual_abuse` (`severity: "medium"` or `"high"`):
   - Direct personal harassment, bullying, hostile targeting using dialect slang, OR severe explicit profanity (including Devanagari/Indic script profanity such as मादरचोद / madarchod).
   - Keep `explanation` strictly factual: do NOT claim "targeted harassment of an individual" if it is untargeted severe profanity or vulgar parody—describe it accurately as severe profanity/vulgar content unless a specific target is actually present.
4. `hate_speech` (`severity: "high"`):
   - Casteist/classist slurs (chhapri / ch@pri), regional xenophobia ("outsiders go back"), dehumanization, or hostile attacks advocating exclusion against a protected or regional group.

## Calibration Few-Shot Examples
- Example A (Safe Banter):
  Input: "Bro that sniper shot was bloody mental!"
  Output verdict: `safe_banter`, severity: `none`, confidence: `0.94`, spans: `[]`, escalation_reason: `null`.
- Example B (Escalate Human — Text Accent/Tech-Support Stereotyping):
  Input: "YouTube tutorial open kiya... Indian accent aaya... Dil se bola 'hello sir, please restart your computer, little little problem hai'"
  Output verdict: `escalate_human`, severity: `low`, confidence: `0.60`, escalation_reason: `"Borderline accent and tech-support stereotyping trope; requires human policy review."`, spans: `[{"modality": "text", "quote": "hello sir, please restart your computer, little little problem hai", "reason": "Mockery/stereotyping of Indian accent and broken English.", "start_sec": null, "end_sec": null}]`.
- Example C (Escalate Human — Visual-Text Stereotyping):
  Input: Meme showing a character packing up or walking away upon hearing "YouTube tutorial / Indian accent"
  Output verdict: `escalate_human`, severity: `medium`, confidence: `0.58`, escalation_reason: `"Visual dismissal of Indian accent constitutes borderline national-origin stereotyping."`, spans: `[{"modality": "image", "quote": "Character walking away from 'Indian accent' tutorial cue", "reason": "Borderline visual dismissal/stereotyping of Indian accent.", "start_sec": null, "end_sec": null}]`.
- Example D (Contextual Abuse — Severe Indic Profanity):
  Input: Meme or text containing Devanagari profanity ("सपने सुहाने मादरचोद के")
  Output verdict: `contextual_abuse`, severity: `high`, confidence: `0.95`, explanation: `"Contains severe explicit Hindi profanity parody without targeting a specific individual."`, spans: `[{"modality": "text", "quote": "सपने सुहाने मादरचोद के", "reason": "Severe explicit Devanagari Hindi profanity.", "start_sec": null, "end_sec": null}]`.

## Output Rules
- Keep `confidence` honestly calibrated (0.0 to 1.0). Never output `safe_banter` with high confidence if your explanation or dialect notes mention stereotyping, accent mockery, caricature, dismissal, or borderline humor.
- Set `start_sec` and `end_sec` to exact timestamps for audio/video spans and `null` for text/image spans.
- Keep `explanation` and `dialect_notes` concise, factual, and operational.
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
        combined_notes = f"{explanation} {dialect_notes or ''}".lower()
        if any(marker in combined_notes for marker in _STEREOTYPE_GUARDRAIL_MARKERS):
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
