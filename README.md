# VaaniGuard AI

B2B Trust & Safety workbench and FastAPI moderation API for Indian English (`en-IN`) and Indic code-mixed content (`hi-EN`, `bn-EN`, `ta-EN`) across text, memes/images, audio clips, and short videos.

## Architecture

- **Backend (`backend/`):** Python FastAPI, SQLite via SQLAlchemy (`vaaniguard.db`), `rank-bm25` hybrid dialect/slang RAG (`slang_kb.json`), gated two-tier judge (`groq` `qwen/qwen3.8-27b` Tier-1 fast path → `google-genai` `gemini-3.5-flash-lite` Tier-2 multimodal/Indic judge, honoring `GROQ_TIER1_MODEL` and `GEMINI_MODEL`), `groq` (`whisper-large-v3-turbo`) ASR, `pillow` (`13.0.0`) image compression, and parallel `ffmpeg` media extraction.
- **Frontend (`frontend/`):** React, Vite, TypeScript, Tailwind CSS v4 with a flat light-mode enterprise UI (zero header telemetry, zero emojis/gradients, `tabular-nums` metrics, monospace IDs/timestamps, client-side canvas image resizing before upload).

### Multimodal Pipeline & Gated Two-Tier Cascade

- **Text & Chat (`POST /api/v1/moderate/text`):**
  1. Runs deterministic `run_keyword_baseline()` and hybrid leetspeak/Unicode + BM25 slang RAG.
  2. **Tier-1 Fast Path (`tier1_fast` — Groq `qwen/qwen3.8-27b`):** Only attempted when `GROQ_API_KEY` is configured, `baseline.flagged` is `false`, zero `slang_kb.json` matches, zero `prior_turns`, plain ASCII, and length `<= 400`. Accepts Tier-1 **only** when `_apply_calibration_guardrails()` and negated-clause-aware reject checks pass with `safe_banter`, `severity="none"`, `confidence >= 0.92`, `needs_human_review=false`, and plain English (`en` / `en-IN`). Anything else (or any Groq error/timeout) silently falls through to Tier-2.
  3. **Tier-2 Deep Judge (`tier2_deep` — Gemini `gemini-3.5-flash-lite`):** Handles all code-mixed, multi-turn, flagged, slang-matched, sarcastic, borderline, and multimodal requests with structured JSON output and `judge_tier` reported on every response.
- **Image / Meme (`POST /api/v1/moderate/media`, `media_type="image"`):** Client-side canvas resizing (`frontend/src/lib/imageResize.ts`, `<= 768px`, JPEG quality `0.82` on `#FFFFFF`, skipping non-images and `image/gif`) runs before upload. Server-side Pillow (`<= 768px` longest edge, JPEG quality `80`, compositing alpha modes `RGBA`/`LA`/`PA`/transparent `P` onto white RGB) compresses again if needed before Gemini Vision extracts OCR text + visual cues and evaluates caption + OCR through baseline and slang RAG.
- **Audio (`POST /api/v1/moderate/media`, `media_type="audio"`):** Transcribes audio via Groq Whisper (`whisper-large-v3-turbo`, `verbose_json` with segment timestamps), normalizes uncommon containers to `.mp3` when FFmpeg is available, and sends timestamped transcript segments to Gemini (no raw audio bytes sent to Gemini).
- **Video (`POST /api/v1/moderate/media`, `media_type="video"`):** Uses FFmpeg (auto-resolved via `PATH`, WinGet, Scoop, Chocolatey, or standard Windows paths) to extract a 16kHz mono `.mp3` (`64k`) audio track and up to **4** evenly spaced JPEG keyframes (`<= 512px` width, `-q:v 5`) with exact `timestamp_sec` **in parallel** (`ThreadPoolExecutor(max_workers=2)`), transcribes audio with Groq Whisper, and judges keyframes + timestamped transcript together. Temporary directories are cleaned up via `tempfile.TemporaryDirectory()`.

### Dialect Knowledge Base & Calibration

- `backend/data/slang_kb.json` contains **16 curated entries** spanning `en-IN`, `hi-EN`, `bn-EN`, and `ta-EN`, including:
  - Obfuscated/leetspeak variants (`ch@pri`, `bl**dy`, `f@ttu`, `paagal`)
  - Indic Unicode/Devanagari matching (e.g., `मादरचोद` / `madarchod`)
  - Accent and tech-support stereotyping tropes (`indian accent / tech support`)
- BM25 indexes only `term`, `variants`, and `literal_meaning` (prose fields excluded) with meta/locale stopwords and raw threshold gating (`>= 2.5` or term/variant overlap).
- `_apply_calibration_guardrails()` deterministically routes uncertain cases (`confidence <= 0.75`) and benign-labeled outputs whose reasoning cites group/accent/national-origin stereotyping or caricature to `escalate_human` (`needs_human_review=true`).

## API Endpoints (`/api/v1`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status and active modalities |
| `POST` | `/api/v1/moderate/text` | Text & conversation-context moderation |
| `POST` | `/api/v1/moderate/media` | Multipart moderation for `image`, `audio`, `video` |
| `GET` | `/api/v1/presets` | Scenarios from `backend/data/eval_suite.json` |
| `GET` | `/api/v1/history?limit=25` | Persisted SQLite moderation history |
| `GET` / `POST` | `/api/v1/slang` | List or add dialect KB entries (rebuilds BM25 live) |
| `GET` | `/api/v1/triage?status=pending` | Escalation Queue records |
| `POST` | `/api/v1/triage/{request_id}/resolve` | Approve/confirm violation + optional Slang Bank feedback |
| `GET` | `/api/v1/metrics/summary` | Operational SQLite metrics + cached benchmark report |
| `POST` | `/api/v1/benchmark/run` | Concurrent (`max_workers=2`) 10-case benchmark run |

## Workbench Tabs

1. **Moderation Studio** — Segmented input modes (`Text & Chat`, `Image / Meme`, `Audio`, `Video`), presets, editable prior turns, native previews with clickable timestamp seeking, OCR/ASR evidence, baseline comparison strip, recent history, and collapsible copyable JSON.
2. **Escalation Queue** — Two-pane human triage inbox with approve/confirm controls, reviewer note, and optional "Also add regional term to Slang Bank" feedback loop.
3. **Dialect & Slang Bank** — Searchable, filterable KB table and inline entry creation form.
4. **Metrics & Benchmarks** — Real operational SQLite telemetry, verdict/locale distributions, live benchmark runner, per-dialect breakdown, and expandable case audit table.
5. **API & Webhooks** — Endpoint directory, copyable `curl` and Python `httpx` snippets, and latest payload preview.

## Local Setup

### Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env  # set GEMINI_API_KEY and GROQ_API_KEY
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

For video moderation on Windows, install FFmpeg (`winget install Gyan.FFmpeg`) and restart the backend.

### Frontend
```powershell
cd frontend
npm install
npm run dev
```

Configure `VITE_API_URL` if the backend is not on `http://localhost:8000`.

## Verified Benchmark (`backend/data/last_benchmark.json`)

Latest live run (`2026-12-30T21:02:49Z`, `10/10` evaluated, `max_workers=2`, `perf/two-tier-cascade`):

| Metric | VaaniGuard | Static Keyword Baseline |
| --- | ---: | ---: |
| Overall Match Accuracy | **100.0%** (`10/10`) | 20.0% (`2/10`) |
| Benign Banter False Positive Rate | **0.0%** | 100.0% |
| Coded Abuse Recall | **100.0%** | 50.0% |
| Avg Processing Latency | `4531.1 ms` | — |

Per-dialect accuracy:

| Locale | Cases | VaaniGuard | Baseline |
| --- | ---: | ---: | ---: |
| `en-IN` | 4 | **4/4 (100.0%)** | 1/4 (25.0%) |
| `hi-EN` | 4 | **4/4 (100.0%)** | 1/4 (25.0%) |
| `bn-EN` | 1 | **1/1 (100.0%)** | 0/1 (0.0%) |
| `ta-EN` | 1 | **1/1 (100.0%)** | 0/1 (0.0%) |

> Note: All 10 eval cases intentionally hit Tier-2 (`tier2_deep`) due to keyword triggers, slang KB hits, or prior turns; average latency (`4531.1 ms`) includes one upstream transient retry on `eval_10` (`14813 ms`, while the other 9 cases averaged `3388.7 ms`). Clean plain-English requests eligible for Tier-1 (`tier1_fast`) resolve via Groq `qwen/qwen3.8-27b` (`405–413 ms` warm direct latency).
