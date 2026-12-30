---
name: vaaniguard-rules
description: Engineering and anti-AI-slop UI standards for VaaniGuard AI (Trust & Safety Workbench + FastAPI Moderation API).
---

# VaaniGuard AI — Project Skill & Guardrails

## 1. Anti-"Vibe-Coded" UI Standards (Strict)
Design for utilitarian, editorial clarity (similar to Stripe Dashboard, GitHub, Linear, or Wikipedia-grade information density)—never like an AI-generated marketing template.
- **Surfaces:** Flat `#F8FAFC` page canvas, `#FFFFFF` panels, crisp `1px solid #E2E8F0` borders, tight corner radius (`rounded-md` or `rounded-lg`). No glassmorphism, no heavy drop shadows, no background gradients, no decorative blobs.
- **Typography & Density:** `Inter` sans-serif for UI, monospace (`font-mono`) for IDs, JSON, and timestamps, and `tabular-nums` for all scores, counts, and confidence figures. Keep copy terse and functional—no marketing slogans, hype subtitles, or filler descriptions.
- **Color Discipline:** Neutral slate (`#1E293B` / `#475569` / `#64748B`) does 90% of the visual work. Reserve semantic colors strictly for verdict states using muted tinted pills with hairline borders:
  - Safe Banter: `bg-emerald-50 text-emerald-800 border-emerald-200`
  - Contextual Abuse / Hate Speech: `bg-rose-50 text-rose-800 border-rose-200`
  - Escalate Human: `bg-amber-50 text-amber-800 border-amber-200`
- **Explicitly Banned Elements:**
  - Zero emojis anywhere in UI labels, buttons, or headings.
  - Zero pulsing/blinking "live" dots, fake counters, or vanity telemetry in the header (all metrics stay inside the "Metrics & Benchmarks" tab).
  - Zero purple/indigo-to-cyan AI gradients, sparkle icons, or "Powered by AI" badges.
  - Zero mock/hardcoded placeholder numbers presented as real results.

## 2. Backend & Data Integrity
- Keep `backend/app/schemas.py` and `frontend/src/types/moderation.ts` strictly synchronized.
- Every moderation endpoint MUST run `run_keyword_baseline()` alongside the context-aware judge so baseline comparison is always real and auditable.
- Never overwrite `backend/.env` or hardcode API keys. Read `GEMINI_API_KEY`, `GROQ_API_KEY`, and optional `GEMINI_MODEL` from environment variables.
- Enforce safe fallback handling: if an upstream LLM API call fails or hits rate limits, return a structured HTTP error or explicit degraded state—never fabricate a confident verdict.

## 3. Windows & Token Hygiene
- Use PowerShell-compatible commands only (no Linux `mkdir -p` or `rm -rf`).
- Never scan `node_modules/`, `.venv/`, or `dist/`.
- Verify every backend change with a live test request and every frontend change with `npm run build`.