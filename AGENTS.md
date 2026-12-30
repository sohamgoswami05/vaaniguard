# VaaniGuard AI — Project Rules & Architecture

## Product
B2B Trust & Safety Web Application + FastAPI Moderation API for Indian English (`en-IN`) and Indic code-mixed content (`hi-EN`, `bn-EN`, `ta-EN`).

## Tech Stack
- Backend: Python FastAPI (`backend/`), SQLite via SQLAlchemy, `rank-bm25` for slang RAG, `google-genai` (Gemini Flash) for multimodal/context judging, `groq` (Whisper) for ASR.
- Frontend: React + Vite + TypeScript + Tailwind CSS v4 (`frontend/`).

## Strict UI Rules
- Light-mode enterprise palette: `#F8FAFC` canvas, `#FFFFFF` cards, `#1E293B` ink, `#10B981` emerald active/safe, `#DC2626` crimson violation, `#D97706` amber escalation.
- NEVER add vanity telemetry (active streams, average latency, language counts) to the top header. All metrics live strictly inside the "Metrics & Benchmarks" tab.

## Key Existing Files
- `backend/app/schemas.py` — Canonical Pydantic request/response models.
- `backend/app/pipelines/baseline.py` — Deterministic keyword filter baseline.
- `backend/data/slang_kb.json` — Regional slang & banter-vs-abuse knowledge base.
- `backend/data/eval_suite.json` — Labeled evaluation benchmark suite.
- `frontend/src/types/moderation.ts` — TypeScript mirror of `schemas.py`.

## Windows Constraints
- Always use PowerShell-compatible commands (no Linux `mkdir -p` or `rm -rf`).
- Never overwrite `backend/.env`.

## Project Skill
- Always follow .agent/skills/vaaniguard-rules/SKILL.md for all UI, backend, and verification work.
