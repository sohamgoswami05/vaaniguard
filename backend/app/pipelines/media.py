import glob
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import HTTPException

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov"}
GROQ_NATIVE_AUDIO_EXTENSIONS = {
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".wav",
    ".webm",
    ".ogg",
    ".flac",
}
MAX_VIDEO_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_KEYFRAMES = 4
MAX_FRAME_WIDTH = 512
MAX_AUDIO_UPLOAD_BYTES = 24 * 1024 * 1024  # Groq Whisper limit safety margin


@dataclass
class ExtractedFrame:
    timestamp_sec: float
    image_bytes: bytes
    mime_type: str = "image/jpeg"


@dataclass
class ExtractedVideoBundle:
    audio_bytes: bytes
    audio_filename: str
    frames: List[ExtractedFrame]
    duration_sec: Optional[float]


def _find_binary(name: str) -> Optional[str]:
    direct = shutil.which(name)
    if direct:
        return direct

    exe_name = f"{name}.exe" if os.name == "nt" else name
    candidate_patterns = [
        os.path.expandvars(
            rf"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\**\bin\{exe_name}"
        ),
        os.path.expandvars(rf"%LOCALAPPDATA%\Microsoft\WinGet\Links\{exe_name}"),
        os.path.expandvars(rf"%USERPROFILE%\scoop\shims\{exe_name}"),
        rf"C:\ProgramData\chocolatey\bin\{exe_name}",
        rf"C:\ffmpeg\bin\{exe_name}",
        rf"C:\Program Files\ffmpeg\bin\{exe_name}",
    ]
    for pattern in candidate_patterns:
        matches = glob.glob(pattern, recursive=True)
        for match in matches:
            if os.path.isfile(match):
                return match
    return None


def find_ffmpeg() -> Optional[str]:
    return _find_binary("ffmpeg")


def find_ffprobe() -> Optional[str]:
    return _find_binary("ffprobe")


def _ensure_ffmpeg() -> str:
    ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        raise HTTPException(
            status_code=503,
            detail=(
                "ffmpeg is not installed or not found on PATH/WinGet directories. "
                "Install it to enable video moderation "
                "(Windows: `winget install Gyan.FFmpeg`, macOS: `brew install ffmpeg`, "
                "Linux: `sudo apt install ffmpeg`) and restart the backend."
            ),
        )
    return ffmpeg_path


def _probe_duration_sec(ffmpeg_path: str, video_path: Path) -> Optional[float]:
    ffprobe_path = find_ffprobe()
    if ffprobe_path:
        proc = subprocess.run(
            [
                ffprobe_path,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                val = float(proc.stdout.strip())
                if val > 0:
                    return val
            except ValueError:
                pass

    proc = subprocess.run(
        [ffmpeg_path, "-nostdin", "-i", str(video_path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr or "")
    if match:
        hours, mins, secs = int(match.group(1)), int(match.group(2)), float(match.group(3))
        total = hours * 3600 + mins * 60 + secs
        if total > 0:
            return total
    return None


def _has_audio_stream(video_path: Path) -> bool:
    ffprobe_path = find_ffprobe()
    if not ffprobe_path:
        return True
    proc = subprocess.run(
        [
            ffprobe_path,
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if proc.returncode != 0:
        return True
    return bool(proc.stdout.strip())


def _compute_timestamps(duration_sec: Optional[float], max_frames: int = MAX_KEYFRAMES) -> List[float]:
    if not duration_sec or duration_sec <= 0:
        return [0.0]
    if duration_sec < 1.0:
        return [round(duration_sec * 0.5, 2)]

    count = min(max_frames, max(2, int(duration_sec)))
    start = min(0.2, duration_sec * 0.05)
    end = max(start + 0.1, duration_sec - min(0.2, duration_sec * 0.05))
    if count == 1:
        return [round(duration_sec * 0.5, 2)]
    step = (end - start) / (count - 1)
    return [round(start + i * step, 2) for i in range(count)]


def _extract_audio_mp3(ffmpeg_path: str, video_path: Path, temp_dir: Path) -> Tuple[bytes, str]:
    if not _has_audio_stream(video_path):
        return b"", ""

    mp3_path = temp_dir / "audio.mp3"
    proc = subprocess.run(
        [
            ffmpeg_path,
            "-nostdin",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "64k",
            str(mp3_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode == 0 and mp3_path.exists() and mp3_path.stat().st_size > 0:
        mp3_bytes = mp3_path.read_bytes()
        return mp3_bytes[:MAX_AUDIO_UPLOAD_BYTES], "audio.mp3"

    # Fallback if libmp3lame encoder is unavailable in a minimal ffmpeg build
    wav_path = temp_dir / "audio.wav"
    proc_wav = subprocess.run(
        [
            ffmpeg_path,
            "-nostdin",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc_wav.returncode == 0 and wav_path.exists() and wav_path.stat().st_size > 0:
        return wav_path.read_bytes()[:MAX_AUDIO_UPLOAD_BYTES], "audio.wav"
    return b"", ""


def normalize_audio_to_mp3(audio_bytes: bytes, filename: str) -> Tuple[bytes, str]:
    ext = Path(filename or "audio.wav").suffix.lower()
    if ext in GROQ_NATIVE_AUDIO_EXTENSIONS:
        return audio_bytes, Path(filename or f"audio{ext}").name

    ffmpeg_path = find_ffmpeg()
    if not ffmpeg_path:
        return audio_bytes, f"{Path(filename or 'audio').stem}.wav"

    with tempfile.TemporaryDirectory(prefix="vaaniguard_audio_") as temp_root:
        temp_dir = Path(temp_root)
        in_path = temp_dir / f"input{ext or '.bin'}"
        out_path = temp_dir / "normalized.mp3"
        in_path.write_bytes(audio_bytes)

        proc = subprocess.run(
            [
                ffmpeg_path,
                "-nostdin",
                "-y",
                "-i",
                str(in_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "64k",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return out_path.read_bytes()[:MAX_AUDIO_UPLOAD_BYTES], "normalized.mp3"

    return audio_bytes, f"{Path(filename or 'audio').stem}.wav"


def _extract_keyframes(
    ffmpeg_path: str,
    video_path: Path,
    temp_dir: Path,
    timestamps: List[float],
) -> List[ExtractedFrame]:
    frames: List[ExtractedFrame] = []
    for idx, ts in enumerate(timestamps):
        frame_path = temp_dir / f"frame_{idx:02d}.jpg"
        proc = subprocess.run(
            [
                ffmpeg_path,
                "-nostdin",
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                f"scale='min({MAX_FRAME_WIDTH},iw)':-2",
                "-q:v",
                "5",
                str(frame_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0 and frame_path.exists() and frame_path.stat().st_size > 0:
            frames.append(
                ExtractedFrame(
                    timestamp_sec=ts,
                    image_bytes=frame_path.read_bytes(),
                    mime_type="image/jpeg",
                )
            )
    return frames


def extract_video_assets(
    video_bytes: bytes,
    filename: str,
    max_frames: int = MAX_KEYFRAMES,
) -> ExtractedVideoBundle:
    if not video_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(video_bytes) > MAX_VIDEO_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Video exceeds the 25 MB maximum upload size.",
        )

    ext = Path(filename or "upload.mp4").suffix.lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed formats: .mp4, .webm, .mov.",
        )

    ffmpeg_path = _ensure_ffmpeg()
    try:
        with tempfile.TemporaryDirectory(prefix="vaaniguard_media_") as temp_root:
            temp_dir = Path(temp_root)
            video_path = temp_dir / f"input{ext}"
            # Closed immediately before invoking parallel ffmpeg subprocesses
            video_path.write_bytes(video_bytes)

            duration_sec = _probe_duration_sec(ffmpeg_path, video_path)
            timestamps = _compute_timestamps(duration_sec, max_frames=max_frames)

            with ThreadPoolExecutor(max_workers=2) as executor:
                audio_future = executor.submit(
                    _extract_audio_mp3, ffmpeg_path, video_path, temp_dir
                )
                frames_future = executor.submit(
                    _extract_keyframes, ffmpeg_path, video_path, temp_dir, timestamps
                )
                audio_bytes, audio_filename = audio_future.result()
                frames = frames_future.result()

            if not frames and not audio_bytes:
                raise HTTPException(
                    status_code=422,
                    detail="Could not extract audio or keyframes from the uploaded video.",
                )

            return ExtractedVideoBundle(
                audio_bytes=audio_bytes,
                audio_filename=audio_filename,
                frames=frames,
                duration_sec=duration_sec,
            )
    except HTTPException:
        raise
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(
            status_code=504,
            detail="Timed out while extracting audio and keyframes with ffmpeg.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Media extraction failed: {type(exc).__name__}: {exc}",
        ) from exc
