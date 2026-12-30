import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";
import { fetchTriageQueue, resolveTriageItem } from "../lib/api";
import type { ModerationHistoryItem, VerdictLabel } from "../types/moderation";

interface EscalationQueueProps {
  onQueueChanged?: () => void;
}

const VERDICT_META: Record<
  VerdictLabel,
  { label: string; className: string }
> = {
  safe_banter: {
    label: "Safe Banter",
    className: "bg-emerald-50 text-emerald-800 border-emerald-200",
  },
  contextual_abuse: {
    label: "Contextual Abuse",
    className: "bg-rose-50 text-rose-800 border-rose-200",
  },
  hate_speech: {
    label: "Hate Speech",
    className: "bg-rose-50 text-rose-800 border-rose-200",
  },
  escalate_human: {
    label: "Escalate to Human",
    className: "bg-amber-50 text-amber-800 border-amber-200",
  },
};

const STATUS_BADGE: Record<string, string> = {
  pending: "bg-amber-50 text-amber-800 border-amber-200",
  approved_safe: "bg-emerald-50 text-emerald-800 border-emerald-200",
  confirmed_violation: "bg-rose-50 text-rose-800 border-rose-200",
};

export default function EscalationQueue({
  onQueueChanged,
}: EscalationQueueProps) {
  const [statusFilter, setStatusFilter] = useState<string>("pending");
  const [items, setItems] = useState<ModerationHistoryItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const [reviewerNote, setReviewerNote] = useState<string>("");
  const [addSlang, setAddSlang] = useState<boolean>(false);
  const [slangTerm, setSlangTerm] = useState<string>("");
  const [slangVariants, setSlangVariants] = useState<string>("");
  const [slangLanguage, setSlangLanguage] = useState<string>("en-IN");
  const [slangRegion, setSlangRegion] = useState<string>("Pan-India");
  const [slangMeaning, setSlangMeaning] = useState<string>("");
  const [slangBanter, setSlangBanter] = useState<string>("");
  const [slangAbusive, setSlangAbusive] = useState<string>("");
  const [slangRisk, setSlangRisk] = useState<string>("context_dependent");

  const [resolving, setResolving] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionSuccess, setActionSuccess] = useState<string | null>(null);

  const loadQueue = async (filter: string) => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchTriageQueue(filter);
      setItems(data);
      setSelectedId((prev) =>
        prev && data.some((item) => item.request_id === prev)
          ? prev
          : data[0]?.request_id ?? null
      );
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err.message : "Failed to load escalation queue."
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadQueue(statusFilter);
  }, [statusFilter]);

  const selectedItem =
    items.find((item) => item.request_id === selectedId) ?? null;

  useEffect(() => {
    if (!selectedItem) return;
    setReviewerNote(selectedItem.reviewer_note ?? "");
    setSlangLanguage(selectedItem.language_hint || "en-IN");
    setActionError(null);
    setActionSuccess(null);
  }, [selectedId, selectedItem]);

  const handleResolve = async (
    decision: "approved_safe" | "confirmed_violation"
  ) => {
    if (!selectedItem) return;
    setActionError(null);
    setActionSuccess(null);

    if (addSlang) {
      if (
        !slangTerm.trim() ||
        !slangRegion.trim() ||
        !slangMeaning.trim() ||
        !slangBanter.trim() ||
        !slangAbusive.trim()
      ) {
        setActionError(
          "Fill in all required Slang Bank fields or disable the toggle."
        );
        return;
      }
    }

    setResolving(true);
    try {
      const res = await resolveTriageItem(selectedItem.request_id, {
        decision,
        reviewer_note: reviewerNote.trim() || null,
        new_slang: addSlang
          ? {
              term: slangTerm.trim(),
              variants: slangVariants
                .split(",")
                .map((v) => v.trim())
                .filter(Boolean),
              language: slangLanguage.trim(),
              region: slangRegion.trim(),
              literal_meaning: slangMeaning.trim(),
              banter_context: slangBanter.trim(),
              abusive_context: slangAbusive.trim(),
              default_risk: slangRisk,
            }
          : null,
      });

      const slangMsg = res.added_slang
        ? ` Added '${res.added_slang.term}' (${res.added_slang.id}) to Slang Bank.`
        : "";
      setActionSuccess(
        `Marked ${res.request_id} as ${res.review_status.replace(/_/g, " ")}.${slangMsg}`
      );
      setAddSlang(false);
      setSlangTerm("");
      setSlangVariants("");
      setSlangMeaning("");
      setSlangBanter("");
      setSlangAbusive("");
      await loadQueue(statusFilter);
      onQueueChanged?.();
    } catch (err: unknown) {
      setActionError(
        err instanceof Error ? err.message : "Could not resolve triage item."
      );
    } finally {
      setResolving(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3">
        <div className="flex items-center gap-2">
          {[
            { id: "pending", label: "Pending" },
            { id: "approved_safe", label: "Approved Safe" },
            { id: "confirmed_violation", label: "Confirmed Violation" },
            { id: "all", label: "All Escalations" },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setStatusFilter(opt.id)}
              className={`rounded-md border px-2.5 py-1 text-xs font-medium ${
                statusFilter === opt.id
                  ? "border-slate-900 bg-slate-900 text-white"
                  : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <span className="font-mono text-xs tabular-nums text-slate-500">
          {items.length} items
        </span>
      </div>

      {actionSuccess && (
        <div className="flex items-center gap-2 rounded-md border border-emerald-200 bg-emerald-50 px-3 py-2 text-xs text-emerald-900">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          <span>{actionSuccess}</span>
        </div>
      )}

      {/* Two-pane inbox */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Queue List */}
        <section className="overflow-hidden rounded-lg border border-slate-200 bg-white lg:col-span-5">
          <div className="border-b border-slate-200 px-4 py-2.5">
            <h2 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
              Review Queue
            </h2>
          </div>

          {loading ? (
            <p className="p-4 text-xs text-slate-500">Loading queue...</p>
          ) : error ? (
            <p className="p-4 text-xs text-rose-700">{error}</p>
          ) : items.length === 0 ? (
            <p className="p-6 text-xs text-slate-500">
              No items in the {statusFilter.replace(/_/g, " ")} queue.
            </p>
          ) : (
            <ul className="max-h-[600px] divide-y divide-slate-100 overflow-y-auto">
              {items.map((item) => {
                const isSelected = selectedId === item.request_id;
                const statusStyle =
                  STATUS_BADGE[item.review_status] ??
                  "bg-slate-50 text-slate-700 border-slate-200";
                return (
                  <li key={item.request_id}>
                    <button
                      type="button"
                      onClick={() => setSelectedId(item.request_id)}
                      className={`w-full px-4 py-3 text-left transition-colors hover:bg-slate-50 ${
                        isSelected
                          ? "border-l-2 border-l-amber-600 bg-slate-50"
                          : "border-l-2 border-l-transparent bg-white"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[11px] text-slate-500">
                          {item.request_id} · {item.language_hint}
                        </span>
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${statusStyle}`}
                        >
                          {item.review_status.replace(/_/g, " ")}
                        </span>
                      </div>
                      <p className="mt-1 line-clamp-2 text-xs font-medium text-slate-900">
                        {item.content}
                      </p>
                      <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500">
                        <span className="font-mono">{item.media_type}</span>
                        <span className="font-mono tabular-nums">
                          conf: {(item.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Evidence Inspector */}
        <section className="lg:col-span-7">
          {!selectedItem ? (
            <div className="flex min-h-[360px] flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center">
              <h3 className="text-sm font-semibold text-slate-800">
                Select an Item to Review
              </h3>
              <p className="mt-1 max-w-sm text-xs text-slate-500">
                Borderline or ambiguous moderation cases routed by the judge
                appear here for human analyst resolution.
              </p>
            </div>
          ) : (
            <div className="rounded-lg border border-slate-200 bg-white">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded border px-2 py-0.5 text-xs font-semibold ${
                      VERDICT_META[selectedItem.verdict].className
                    }`}
                  >
                    {VERDICT_META[selectedItem.verdict].label}
                  </span>
                  <span className="font-mono text-xs text-slate-600">
                    {selectedItem.request_id}
                  </span>
                  <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[11px] text-slate-600">
                    {selectedItem.language_hint}
                  </span>
                </div>
                <span className="font-mono text-xs tabular-nums text-slate-700">
                  Confidence: {(selectedItem.confidence * 100).toFixed(1)}%
                </span>
              </div>

              <div className="space-y-4 p-4">
                {selectedItem.response.escalation_reason && (
                  <div className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                    <span className="font-semibold">Escalation reason: </span>
                    {selectedItem.response.escalation_reason}
                  </div>
                )}

                <div>
                  <h3 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    Flagged Content
                  </h3>
                  <p className="mt-1 rounded-md border border-slate-200 bg-slate-50 px-3 py-2.5 text-sm text-slate-900">
                    {selectedItem.content}
                  </p>
                </div>

                {selectedItem.prior_turns.length > 0 && (
                  <div>
                    <h3 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Prior Conversation Context
                    </h3>
                    <ul className="mt-1 space-y-1 rounded-md border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700">
                      {selectedItem.prior_turns.map((turn, idx) => (
                        <li key={idx}>
                          <span className="font-semibold text-slate-900">
                            {turn.speaker}:
                          </span>{" "}
                          {turn.text}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                    <h4 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Analyst Explanation
                    </h4>
                    <p className="mt-1 text-xs leading-relaxed text-slate-700">
                      {selectedItem.response.explanation}
                    </p>
                    {selectedItem.response.dialect_notes && (
                      <p className="mt-2 border-t border-slate-200 pt-2 text-xs text-slate-600">
                        <span className="font-medium text-slate-800">
                          Dialect note:{" "}
                        </span>
                        {selectedItem.response.dialect_notes}
                      </p>
                    )}
                  </div>

                  <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                    <h4 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Baseline Keyword Filter
                    </h4>
                    <div className="mt-1.5 flex items-center gap-2">
                      <span
                        className={`rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium ${
                          selectedItem.response.baseline.flagged
                            ? "border-rose-200 bg-rose-50 text-rose-800"
                            : "border-emerald-200 bg-emerald-50 text-emerald-800"
                        }`}
                      >
                        {selectedItem.response.baseline.verdict}
                      </span>
                      <span className="text-xs text-slate-600">
                        {selectedItem.response.baseline.matched_terms.length > 0
                          ? selectedItem.response.baseline.matched_terms.join(
                              ", "
                            )
                          : "No matched keywords"}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Reviewer Controls */}
                <div className="space-y-3 border-t border-slate-200 pt-4">
                  <div>
                    <label
                      htmlFor="reviewer-note"
                      className="mb-1 block text-xs font-medium text-slate-700"
                    >
                      Reviewer Note
                    </label>
                    <textarea
                      id="reviewer-note"
                      rows={2}
                      value={reviewerNote}
                      onChange={(e) => setReviewerNote(e.target.value)}
                      placeholder="Document why this case was approved as banter or confirmed as a violation..."
                      className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
                    />
                  </div>

                  <label className="flex items-center gap-2 text-xs font-medium text-slate-700">
                    <input
                      type="checkbox"
                      checked={addSlang}
                      onChange={(e) => setAddSlang(e.target.checked)}
                      className="h-3.5 w-3.5 rounded border-slate-300"
                    />
                    Also add regional term to Slang Bank
                  </label>

                  {addSlang && (
                    <div className="grid grid-cols-1 gap-2.5 rounded-md border border-slate-200 bg-slate-50 p-3 sm:grid-cols-2">
                      <input
                        type="text"
                        value={slangTerm}
                        onChange={(e) => setSlangTerm(e.target.value)}
                        placeholder="Term *"
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      />
                      <input
                        type="text"
                        value={slangVariants}
                        onChange={(e) => setSlangVariants(e.target.value)}
                        placeholder="Variants (comma-separated)"
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      />
                      <select
                        value={slangLanguage}
                        onChange={(e) => setSlangLanguage(e.target.value)}
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      >
                        <option value="en-IN">en-IN</option>
                        <option value="hi-EN">hi-EN</option>
                        <option value="bn-EN">bn-EN</option>
                        <option value="ta-EN">ta-EN</option>
                      </select>
                      <select
                        value={slangRisk}
                        onChange={(e) => setSlangRisk(e.target.value)}
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      >
                        <option value="low">low</option>
                        <option value="low_to_medium">low_to_medium</option>
                        <option value="context_dependent">
                          context_dependent
                        </option>
                        <option value="high">high</option>
                      </select>
                      <input
                        type="text"
                        value={slangRegion}
                        onChange={(e) => setSlangRegion(e.target.value)}
                        placeholder="Region *"
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      />
                      <input
                        type="text"
                        value={slangMeaning}
                        onChange={(e) => setSlangMeaning(e.target.value)}
                        placeholder="Literal meaning *"
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      />
                      <textarea
                        rows={2}
                        value={slangBanter}
                        onChange={(e) => setSlangBanter(e.target.value)}
                        placeholder="Banter context *"
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs sm:col-span-2"
                      />
                      <textarea
                        rows={2}
                        value={slangAbusive}
                        onChange={(e) => setSlangAbusive(e.target.value)}
                        placeholder="Abusive context *"
                        className="rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs sm:col-span-2"
                      />
                    </div>
                  )}

                  {actionError && (
                    <div className="flex items-start gap-2 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                      <span>{actionError}</span>
                    </div>
                  )}

                  <div className="flex flex-wrap items-center justify-end gap-2">
                    <button
                      type="button"
                      disabled={resolving}
                      onClick={() => handleResolve("approved_safe")}
                      className="rounded-md border border-emerald-700 bg-emerald-50 px-3.5 py-1.5 text-xs font-medium text-emerald-900 hover:bg-emerald-100 disabled:opacity-60"
                    >
                      Approve as Safe Banter
                    </button>
                    <button
                      type="button"
                      disabled={resolving}
                      onClick={() => handleResolve("confirmed_violation")}
                      className="rounded-md bg-rose-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-rose-800 disabled:bg-slate-400"
                    >
                      Confirm Violation
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
