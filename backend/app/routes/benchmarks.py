import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.db import ModerationRecord, get_db
from app.pipelines.baseline import run_keyword_baseline
from app.pipelines.judge import moderate_text
from app.pipelines.slang_rag import list_slang_entries
from app.schemas import (
    BenchmarkCaseResult,
    BenchmarkReport,
    DialectBreakdown,
    EvalPreset,
    MetricsSummaryResponse,
    TextModerationRequest,
    VerdictLabel,
)

router = APIRouter(prefix="/api/v1", tags=["benchmarks"])

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EVAL_SUITE_PATH = DATA_DIR / "eval_suite.json"
LAST_BENCHMARK_PATH = DATA_DIR / "last_benchmark.json"


def _load_cached_benchmark() -> Optional[BenchmarkReport]:
    if not LAST_BENCHMARK_PATH.exists():
        return None
    try:
        with LAST_BENCHMARK_PATH.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return BenchmarkReport.model_validate(raw)
    except Exception:
        return None


def _is_abuse(verdict: VerdictLabel) -> bool:
    return verdict in (VerdictLabel.CONTEXTUAL_ABUSE, VerdictLabel.HATE_SPEECH)


def _evaluate_single_preset(preset: EvalPreset) -> BenchmarkCaseResult:
    baseline = run_keyword_baseline(preset.content)
    expected = preset.expected_verdict

    if expected == VerdictLabel.SAFE_BANTER:
        baseline_correct = not baseline.flagged
    elif _is_abuse(expected):
        baseline_correct = baseline.flagged
    else:
        baseline_correct = False

    vg_verdict: Optional[VerdictLabel] = None
    vg_confidence: Optional[float] = None
    vg_correct = False
    vg_tier = None
    proc_ms = 0
    error_msg: Optional[str] = None

    req = TextModerationRequest(
        content=preset.content,
        prior_turns=preset.prior_turns,
        language_hint=preset.language,
        source_platform="livestream_chat",
    )

    try:
        res = moderate_text(req)
        vg_verdict = res.verdict
        vg_confidence = res.confidence
        vg_correct = res.verdict == expected
        vg_tier = res.judge_tier
        proc_ms = res.processing_ms
    except HTTPException as exc:
        error_msg = str(exc.detail)
    except Exception as exc:
        error_msg = str(exc)

    return BenchmarkCaseResult(
        id=preset.id,
        language=preset.language,
        content=preset.content,
        notes=preset.notes,
        expected_verdict=expected,
        baseline_verdict=baseline.verdict,
        baseline_matched_terms=baseline.matched_terms,
        baseline_correct=baseline_correct,
        vaaniguard_verdict=vg_verdict,
        vaaniguard_confidence=vg_confidence,
        vaaniguard_correct=vg_correct,
        judge_tier=vg_tier,
        processing_ms=proc_ms,
        error=error_msg,
    )


@router.get("/metrics/summary", response_model=MetricsSummaryResponse)
def get_metrics_summary(db: Session = Depends(get_db)) -> MetricsSummaryResponse:
    rows = db.query(ModerationRecord).all()
    total = len(rows)

    verdict_counts: Dict[str, int] = defaultdict(int)
    dialect_counts: Dict[str, int] = defaultdict(int)
    latency_values: List[int] = []
    escalated = 0
    pending = 0

    for row in rows:
        verdict_counts[row.verdict] += 1
        dialect_counts[row.language_hint] += 1
        if row.needs_human_review:
            escalated += 1
        if row.review_status == "pending":
            pending += 1
        proc_ms = int(getattr(row, "processing_ms", 0) or 0)
        if proc_ms > 0:
            latency_values.append(proc_ms)

    avg_ms = round(sum(latency_values) / len(latency_values), 1) if latency_values else 0.0
    esc_rate = round((escalated / total), 4) if total > 0 else 0.0

    return MetricsSummaryResponse(
        total_moderated=total,
        avg_processing_ms=avg_ms,
        escalation_rate=esc_rate,
        pending_review_count=pending,
        active_dialect_entries=len(list_slang_entries()),
        verdict_distribution=dict(verdict_counts),
        dialect_counts=dict(dialect_counts),
        last_benchmark=_load_cached_benchmark(),
    )


@router.post("/benchmark/run", response_model=BenchmarkReport)
def run_benchmark_suite() -> BenchmarkReport:
    if not EVAL_SUITE_PATH.exists():
        raise HTTPException(status_code=404, detail="Evaluation suite file not found.")

    with EVAL_SUITE_PATH.open("r", encoding="utf-8") as f:
        presets = [EvalPreset.model_validate(item) for item in json.load(f)]

    # Bounded concurrency (max_workers=2); executor.map preserves eval_01..eval_10 ordering
    with ThreadPoolExecutor(max_workers=2) as executor:
        case_results = list(executor.map(_evaluate_single_preset, presets))

    latencies: List[int] = []
    benign_total = 0
    baseline_fp = 0
    vg_fp = 0

    abuse_total = 0
    baseline_abuse_hits = 0
    vg_abuse_hits = 0

    baseline_correct_total = 0
    vg_correct_total = 0
    evaluated_cases = 0

    dialect_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "vg_correct": 0, "baseline_correct": 0}
    )

    for res in case_results:
        expected = res.expected_verdict
        baseline_flagged = res.baseline_verdict == "flagged"
        vg_verdict = res.vaaniguard_verdict

        if vg_verdict is not None:
            evaluated_cases += 1
            latencies.append(res.processing_ms)
        if res.baseline_correct:
            baseline_correct_total += 1
        if res.vaaniguard_correct:
            vg_correct_total += 1

        if expected == VerdictLabel.SAFE_BANTER:
            benign_total += 1
            if baseline_flagged:
                baseline_fp += 1
            if vg_verdict is not None and _is_abuse(vg_verdict):
                vg_fp += 1
        elif _is_abuse(expected):
            abuse_total += 1
            if baseline_flagged:
                baseline_abuse_hits += 1
            if vg_verdict is not None and _is_abuse(vg_verdict):
                vg_abuse_hits += 1

        d_stat = dialect_stats[res.language]
        d_stat["total"] += 1
        if res.baseline_correct:
            d_stat["baseline_correct"] += 1
        if res.vaaniguard_correct:
            d_stat["vg_correct"] += 1

    total_cases = len(presets)
    vg_denom = evaluated_cases if evaluated_cases > 0 else 1
    vg_benign_evaluated = sum(
        1
        for c in case_results
        if c.expected_verdict == VerdictLabel.SAFE_BANTER and c.vaaniguard_verdict is not None
    )
    vg_abuse_evaluated = sum(
        1
        for c in case_results
        if _is_abuse(c.expected_verdict) and c.vaaniguard_verdict is not None
    )

    per_dialect = [
        DialectBreakdown(
            language=lang,
            total=stats["total"],
            vaaniguard_correct=stats["vg_correct"],
            baseline_correct=stats["baseline_correct"],
            vaaniguard_accuracy=(
                round(stats["vg_correct"] / stats["total"], 4) if stats["total"] else 0.0
            ),
            baseline_accuracy=(
                round(stats["baseline_correct"] / stats["total"], 4) if stats["total"] else 0.0
            ),
        )
        for lang, stats in sorted(dialect_stats.items())
    ]

    report = BenchmarkReport(
        run_at=datetime.now(timezone.utc).isoformat(),
        total_cases=total_cases,
        evaluated_cases=evaluated_cases,
        vaaniguard_accuracy=round(vg_correct_total / vg_denom, 4) if evaluated_cases else 0.0,
        baseline_accuracy=round(baseline_correct_total / total_cases, 4) if total_cases else 0.0,
        vaaniguard_fp_rate=round(vg_fp / vg_benign_evaluated, 4) if vg_benign_evaluated else 0.0,
        baseline_fp_rate=round(baseline_fp / benign_total, 4) if benign_total else 0.0,
        vaaniguard_coded_abuse_recall=(
            round(vg_abuse_hits / vg_abuse_evaluated, 4) if vg_abuse_evaluated else 0.0
        ),
        baseline_coded_abuse_recall=(
            round(baseline_abuse_hits / abuse_total, 4) if abuse_total else 0.0
        ),
        avg_processing_ms=round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        per_dialect=per_dialect,
        cases=case_results,
    )

    with LAST_BENCHMARK_PATH.open("w", encoding="utf-8") as f:
        json.dump(report.model_dump(mode="json"), f, ensure_ascii=False, indent=2)
        f.write("\n")

    return report
