import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import HTTPException
from groq import Groq

from app.pipelines.media import GROQ_NATIVE_AUDIO_EXTENSIONS, normalize_audio_to_mp3
from app.schemas import TranscriptSegment

_BACKEND_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_BACKEND_DIR / ".env")

DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB

_groq_lock = threading.Lock()
_groq_client: Optional[Groq] = None
_groq_client_key: Optional[str] = None


@dataclass
class TranscriptionResult:
    text: str
    detected_language: str
    segments: List[TranscriptSegment]


def _get_groq_client(api_key: str) -> Groq:
    global _groq_client, _groq_client_key
    with _groq_lock:
        if _groq_client is None or _groq_client_key != api_key:
            _groq_client = Groq(api_key=api_key)
            _groq_client_key = api_key
        return _groq_client


def _read_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _sanitize_error_detail(raw: str, api_key: str) -> str:
    msg = raw.strip()
    if api_key and api_key in msg:
        msg = msg.replace(api_key, "[REDACTED]")
    return msg[:300]


def _map_groq_error(exc: Exception, api_key: str) -> HTTPException:
    detail = _sanitize_error_detail(str(exc), api_key)
    lowered = detail.lower()
    if any(
        tok in lowered
        for tok in ("invalid_api_key", "invalid api key", "api_key", "401", "403", "unauthorized")
    ):
        return HTTPException(
            status_code=503,
            detail=f"Groq ASR authentication failed. Verify GROQ_API_KEY in backend/.env. ({detail})",
        )
    if any(
        tok in lowered
        for tok in ("rate_limit", "rate limit", "429", "quota", "unavailable", "503", "overloaded")
    ):
        return HTTPException(
            status_code=503,
            detail=f"Groq Whisper ASR is temporarily rate-limited or unavailable. ({detail})",
        )
    if any(tok in lowered for tok in ("connection", "timeout", "getaddrinfo", "network")):
        return HTTPException(
            status_code=503,
            detail=f"Unable to reach the Groq ASR endpoint. ({detail})",
        )
    return HTTPException(
        status_code=502,
        detail=f"Upstream Groq Whisper transcription failed: {detail}",
    )


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language_hint: Optional[str] = None,
) -> TranscriptionResult:
    if not audio_bytes:
        return TranscriptionResult(
            text="",
            detected_language=(language_hint or "unknown"),
            segments=[],
        )
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Audio file exceeds the 25 MB maximum upload size for Whisper ASR.",
        )

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is not configured in backend/.env. Add it to enable audio/video ASR.",
        )

    raw_name = Path(filename or "audio.wav").name
    ext = Path(raw_name).suffix.lower()
    if not ext or ext not in GROQ_NATIVE_AUDIO_EXTENSIONS:
        audio_bytes, safe_filename = normalize_audio_to_mp3(audio_bytes, raw_name or "audio.bin")
    else:
        safe_filename = raw_name

    model_name = (
        os.getenv("GROQ_WHISPER_MODEL", DEFAULT_WHISPER_MODEL).strip() or DEFAULT_WHISPER_MODEL
    )

    try:
        client = _get_groq_client(api_key)
        response = client.audio.transcriptions.create(
            file=(safe_filename, audio_bytes),
            model=model_name,
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )
    except Exception as exc:
        raise _map_groq_error(exc, api_key) from exc

    full_text = str(_read_field(response, "text", "") or "").strip()
    detected_lang = str(
        _read_field(response, "language", "") or language_hint or "unknown"
    ).strip()
    raw_segments = _read_field(response, "segments", None) or []

    segments: List[TranscriptSegment] = []
    if isinstance(raw_segments, list):
        for seg in raw_segments:
            seg_text = str(_read_field(seg, "text", "") or "").strip()
            if not seg_text:
                continue
            start_val = float(_read_field(seg, "start", 0.0) or 0.0)
            end_val = float(_read_field(seg, "end", start_val) or start_val)
            segments.append(
                TranscriptSegment(
                    start_sec=round(max(0.0, start_val), 2),
                    end_sec=round(max(start_val, end_val), 2),
                    text=seg_text,
                )
            )

    if not segments and full_text:
        segments.append(TranscriptSegment(start_sec=0.0, end_sec=0.0, text=full_text))

    return TranscriptionResult(
        text=full_text,
        detected_language=detected_lang,
        segments=segments,
    )
