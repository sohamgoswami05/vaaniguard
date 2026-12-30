import { Fragment, useEffect, useState } from "react";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Play,
} from "lucide-react";
import { fetchMetricsSummary, runBenchmarkSuite } from "../lib/api";
import type {
  BenchmarkReport,
  MetricsSummaryResponse,
  VerdictLabel,
} from "../types/moderation";

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

const VERDICT_BADGE: Record<VerdictLabel, string> = {
  safe_banter: "bg-emerald-50 text-emerald-800 border-emerald-200",
  contextual_abuse: "bg-rose-50 text-rose-800 border-rose-200",
  hate_speech: "bg-rose-50 text-rose-800 border-rose-200",
  escalate_human: "bg-amber-50 text-amber-800 border-amber-200",
};

export default function MetricsBenchmarks() {
  const [summary, setSummary] = useState<MetricsSummaryResponse | null>(null);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [runningBenchmark, setRunningBenchmark] = useState<boolean>(false);
  const [benchmarkError, setBenchmarkError] = useState<string | null>(null);
  const [expandedCaseId, setExpandedCaseId] = useState<string | null>(null);

  const loadSummary = async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const data = await fetchMetricsSummary();
      setSummary(data);
      if (data.last_benchmark) {
        setReport(data.last_benchmark);
      }
    } catch (err: unknown) {
      setLoadError(
        err instanceof Error ? err.message : "Failed to load metrics summary."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadSummary();
  }, []);

  const handleRunBenchmark = async () => {
    setRunningBenchmark(true);
    setBenchmarkError(null);
    try {
      const newReport = await runBenchmarkSuite();
      setReport(newReport);
      await loadSummary();
    } catch (err: unknown) {
      setBenchmarkError(
        err instanceof Error ? err.message : "Benchmark run failed."
      );
    } finally {
      setRunningBenchmark(false);
    }
  };

  if (loading && !summary) {
    return (
      <div className="rounded-lg border border-slate-200 bg-white p-6 text-xs text-slate-500">
        Loading operational metrics...
      </div>
    );
  }

  if (loadError && !summary) {
    return (
      <div className="rounded-lg border border-rose-200 bg-rose-50 p-6 text-xs text-rose-800">
        {loadError}
      </div>
    );
  }

  const verdictEntries = Object.entries(summary?.verdict_distribution ?? {});
  const dialectEntries = Object.entries(summary?.dialect_counts ?? {});

  return (
    <div className="space-y-5">
      {/* Operational Telemetry Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <span className="text-xs font-medium text-slate-500">
            Total Moderated
          </span>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {summary?.total_moderated ?? 0}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Persisted SQLite records
          </p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <span className="text-xs font-medium text-slate-500">
            Avg Latency
          </span>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {summary ? `${Math.round(summary.avg_processing_ms)} ms` : "0 ms"}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            End-to-end processing_ms
          </p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <span className="text-xs font-medium text-slate-500">
            Escalation Rate
          </span>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {pct(summary?.escalation_rate ?? 0)}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            <span className="font-mono tabular-nums">
              {summary?.pending_review_count ?? 0}
            </span>{" "}
            pending human review
          </p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <span className="text-xs font-medium text-slate-500">
            Active Dialect Entries
          </span>
          <p className="mt-1 font-mono text-2xl font-semibold tabular-nums text-slate-900">
            {summary?.active_dialect_entries ?? 0}
          </p>
          <p className="mt-1 text-[11px] text-slate-500">
            Indexed in slang_kb.json
          </p>
        </div>
      </div>

      {/* Verdict & Dialect Distribution */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Verdict Distribution
          </h3>
          {verdictEntries.length === 0 ? (
            <p className="mt-2 text-xs text-slate-500">No records yet.</p>
          ) : (
            <ul className="mt-3 space-y-2 text-xs">
              {verdictEntries.map(([verdict, count]) => {
                const total = summary?.total_moderated || 1;
                const widthPct = Math.round((count / total) * 100);
                return (
                  <li key={verdict} className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-slate-700">{verdict}</span>
                      <span className="font-mono tabular-nums text-slate-600">
                        {count} ({widthPct}%)
                      </span>
                    </div>
                    <div className="h-1.5 w-full rounded bg-slate-100">
                      <div
                        className="h-1.5 rounded bg-slate-700"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
            Locale Distribution
          </h3>
          {dialectEntries.length === 0 ? (
            <p className="mt-2 text-xs text-slate-500">No records yet.</p>
          ) : (
            <ul className="mt-3 space-y-2 text-xs">
              {dialectEntries.map(([locale, count]) => {
                const total = summary?.total_moderated || 1;
                const widthPct = Math.round((count / total) * 100);
                return (
                  <li key={locale} className="space-y-1">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-slate-700">{locale}</span>
                      <span className="font-mono tabular-nums text-slate-600">
                        {count} ({widthPct}%)
                      </span>
                    </div>
                    <div className="h-1.5 w-full rounded bg-slate-100">
                      <div
                        className="h-1.5 rounded bg-emerald-700"
                        style={{ width: `${widthPct}%` }}
                      />
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>

      {/* Keyword Baseline vs VaaniGuard Benchmark */}
      <section className="rounded-lg border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Keyword Baseline vs. VaaniGuard Benchmark
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Sequential evaluation across all 10 labeled scenarios in
              eval_suite.json.
              {report && (
                <span className="ml-2 font-mono text-[11px] text-slate-400">
                  Last run: {new Date(report.run_at).toLocaleString()}
                </span>
              )}
            </p>
          </div>
          <button
            type="button"
            disabled={runningBenchmark}
            onClick={handleRunBenchmark}
            className="inline-flex items-center gap-1.5 rounded-md bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800 disabled:bg-slate-400"
          >
            <Play className="h-3.5 w-3.5" />
            {runningBenchmark ? "Running Suite..." : "Run Benchmark Suite"}
          </button>
        </div>

        {benchmarkError && (
          <div className="mx-4 mt-4 flex items-start gap-2 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span>{benchmarkError}</span>
          </div>
        )}

        {!report ? (
          <div className="p-8 text-center text-xs text-slate-500">
            No cached benchmark report yet. Click Run Benchmark Suite to
            compare the static keyword filter against VaaniGuard on all labeled
            scenarios.
          </div>
        ) : (
          <div className="space-y-5 p-4">
            {/* KPI Comparison Row */}
            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  False Positive Rate (Banter)
                </span>
                <div className="mt-2 flex items-baseline justify-between">
                  <div>
                    <span className="block text-[11px] text-slate-500">
                      VaaniGuard
                    </span>
                    <span className="font-mono text-xl font-semibold tabular-nums text-emerald-800">
                      {pct(report.vaaniguard_fp_rate)}
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="block text-[11px] text-slate-500">
                      Keyword Baseline
                    </span>
                    <span className="font-mono text-xl font-semibold tabular-nums text-slate-700">
                      {pct(report.baseline_fp_rate)}
                    </span>
                  </div>
                </div>
              </div>

              <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  Coded Abuse Recall
                </span>
                <div className="mt-2 flex items-baseline justify-between">
                  <div>
                    <span className="block text-[11px] text-slate-500">
                      VaaniGuard
                    </span>
                    <span className="font-mono text-xl font-semibold tabular-nums text-emerald-800">
                      {pct(report.vaaniguard_coded_abuse_recall)}
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="block text-[11px] text-slate-500">
                      Keyword Baseline
                    </span>
                    <span className="font-mono text-xl font-semibold tabular-nums text-slate-700">
                      {pct(report.baseline_coded_abuse_recall)}
                    </span>
                  </div>
                </div>
              </div>

              <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                <span className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  Overall Match Accuracy
                </span>
                <div className="mt-2 flex items-baseline justify-between">
                  <div>
                    <span className="block text-[11px] text-slate-500">
                      VaaniGuard (
                      {report.cases.filter((c) => c.vaaniguard_correct).length}/
                      {report.total_cases} matched)
                    </span>
                    <span className="font-mono text-xl font-semibold tabular-nums text-emerald-800">
                      {pct(report.vaaniguard_accuracy)}
                    </span>
                  </div>
                  <div className="text-right">
                    <span className="block text-[11px] text-slate-500">
                      Keyword Baseline
                    </span>
                    <span className="font-mono text-xl font-semibold tabular-nums text-slate-700">
                      {pct(report.baseline_accuracy)}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* Per-dialect breakdown */}
            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Per-Dialect Accuracy Breakdown
              </h3>
              <div className="overflow-x-auto rounded-md border border-slate-200">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] font-semibold text-slate-600">
                    <tr>
                      <th className="px-3 py-2">Locale</th>
                      <th className="px-3 py-2 text-right">Cases</th>
                      <th className="px-3 py-2 text-right">
                        Baseline Correct
                      </th>
                      <th className="px-3 py-2 text-right">
                        VaaniGuard Correct
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {report.per_dialect.map((row) => (
                      <tr key={row.language}>
                        <td className="px-3 py-2 font-mono font-medium text-slate-900">
                          {row.language}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                          {row.total}
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                          {row.baseline_correct}/{row.total} (
                          {pct(row.baseline_accuracy)})
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums font-medium text-emerald-800">
                          {row.vaaniguard_correct}/{row.total} (
                          {pct(row.vaaniguard_accuracy)})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Expandable Case Audit Table */}
            <div>
              <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                Case-by-Case Audit
              </h3>
              <div className="overflow-x-auto rounded-md border border-slate-200">
                <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                  <thead className="bg-slate-50 text-[11px] font-semibold text-slate-600">
                    <tr>
                      <th className="w-8 px-2 py-2" />
                      <th className="px-3 py-2">Case</th>
                      <th className="px-3 py-2">Locale</th>
                      <th className="px-3 py-2">Expected</th>
                      <th className="px-3 py-2">Baseline</th>
                      <th className="px-3 py-2">VaaniGuard</th>
                      <th className="px-3 py-2 text-right">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {report.cases.map((item) => {
                      const isOpen = expandedCaseId === item.id;
                      return (
                        <Fragment key={item.id}>
                          <tr
                            onClick={() =>
                              setExpandedCaseId(isOpen ? null : item.id)
                            }
                            className="cursor-pointer hover:bg-slate-50"
                          >
                            <td className="px-2 py-2 text-slate-400">
                              {isOpen ? (
                                <ChevronDown className="h-3.5 w-3.5" />
                              ) : (
                                <ChevronRight className="h-3.5 w-3.5" />
                              )}
                            </td>
                            <td className="px-3 py-2 font-mono font-medium text-slate-900">
                              {item.id}
                            </td>
                            <td className="px-3 py-2 font-mono text-slate-600">
                              {item.language}
                            </td>
                            <td className="px-3 py-2">
                              <span
                                className={`rounded border px-1.5 py-0.5 text-[11px] font-medium ${
                                  VERDICT_BADGE[item.expected_verdict]
                                }`}
                              >
                                {item.expected_verdict}
                              </span>
                            </td>
                            <td className="px-3 py-2 font-mono text-[11px]">
                              <span
                                className={
                                  item.baseline_correct
                                    ? "text-emerald-700"
                                    : "text-rose-700"
                                }
                              >
                                {item.baseline_verdict}
                              </span>
                            </td>
                            <td className="px-3 py-2">
                              {item.vaaniguard_verdict ? (
                                <span
                                  className={`rounded border px-1.5 py-0.5 text-[11px] font-medium ${
                                    item.vaaniguard_correct
                                      ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                                      : "border-rose-200 bg-rose-50 text-rose-800"
                                  }`}
                                >
                                  {item.vaaniguard_verdict}
                                </span>
                              ) : (
                                <span className="font-mono text-[11px] text-amber-700">
                                  error
                                </span>
                              )}
                            </td>
                            <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                              {item.processing_ms} ms
                            </td>
                          </tr>
                          {isOpen && (
                            <tr key={`${item.id}-detail`} className="bg-slate-50">
                              <td colSpan={7} className="px-4 py-3 text-xs">
                                <p className="font-medium text-slate-900">
                                  {item.content}
                                </p>
                                <p className="mt-1 text-slate-600">
                                  {item.notes}
                                </p>
                                <div className="mt-2 flex flex-wrap gap-4 font-mono text-[11px] text-slate-600">
                                  <span>
                                    Baseline matched:{" "}
                                    {item.baseline_matched_terms.length > 0
                                      ? item.baseline_matched_terms.join(", ")
                                      : "none"}
                                  </span>
                                  {item.vaaniguard_confidence !== null &&
                                    item.vaaniguard_confidence !== undefined && (
                                      <span>
                                        Confidence:{" "}
                                        {(
                                          item.vaaniguard_confidence * 100
                                        ).toFixed(1)}
                                        %
                                      </span>
                                    )}
                                  {item.error && (
                                    <span className="text-rose-700">
                                      Error: {item.error}
                                    </span>
                                  )}
                                </div>
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
