import { useEffect, useMemo, useState } from "react";
import { Plus, Search, X } from "lucide-react";
import { createSlang, fetchSlang } from "../lib/api";
import type { SlangEntry } from "../types/moderation";

const RISK_OPTIONS = [
  { value: "low", label: "low" },
  { value: "low_to_medium", label: "low_to_medium" },
  { value: "context_dependent", label: "context_dependent" },
  { value: "high", label: "high" },
];

const LANGUAGE_FILTER_OPTIONS = ["all", "en-IN", "hi-EN", "bn-EN", "ta-EN"];

function getRiskClassName(risk: string): string {
  switch (risk) {
    case "high":
      return "bg-rose-50 text-rose-800 border-rose-200";
    case "context_dependent":
      return "bg-amber-50 text-amber-800 border-amber-200";
    case "low_to_medium":
      return "bg-slate-100 text-slate-700 border-slate-300";
    default:
      return "bg-emerald-50 text-emerald-800 border-emerald-200";
  }
}

export default function SlangBank() {
  const [entries, setEntries] = useState<SlangEntry[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [query, setQuery] = useState<string>("");
  const [languageFilter, setLanguageFilter] = useState<string>("all");
  const [riskFilter, setRiskFilter] = useState<string>("all");

  const [showAddForm, setShowAddForm] = useState<boolean>(false);
  const [term, setTerm] = useState<string>("");
  const [variantsInput, setVariantsInput] = useState<string>("");
  const [language, setLanguage] = useState<string>("hi-EN");
  const [region, setRegion] = useState<string>("Pan-India");
  const [literalMeaning, setLiteralMeaning] = useState<string>("");
  const [banterContext, setBanterContext] = useState<string>("");
  const [abusiveContext, setAbusiveContext] = useState<string>("");
  const [defaultRisk, setDefaultRisk] = useState<string>("context_dependent");

  const [submitting, setSubmitting] = useState<boolean>(false);
  const [formError, setFormError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchSlang()
      .then((data) => {
        if (!active) return;
        setEntries(data);
        setLoadError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setLoadError(
          err instanceof Error
            ? err.message
            : "Failed to load dialect knowledge base."
        );
      })
      .finally(() => {
        if (!active) return;
        setLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  const filteredEntries = useMemo(() => {
    const q = query.trim().toLowerCase();
    return entries.filter((entry) => {
      if (languageFilter !== "all" && entry.language !== languageFilter) {
        return false;
      }
      if (riskFilter !== "all" && entry.default_risk !== riskFilter) {
        return false;
      }
      if (!q) return true;
      const haystack = [
        entry.id,
        entry.term,
        entry.variants.join(" "),
        entry.language,
        entry.region,
        entry.literal_meaning,
        entry.banter_context,
        entry.abusive_context,
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [entries, query, languageFilter, riskFilter]);

  const resetForm = () => {
    setTerm("");
    setVariantsInput("");
    setLanguage("hi-EN");
    setRegion("Pan-India");
    setLiteralMeaning("");
    setBanterContext("");
    setAbusiveContext("");
    setDefaultRisk("context_dependent");
    setFormError(null);
  };

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (
      !term.trim() ||
      !region.trim() ||
      !literalMeaning.trim() ||
      !banterContext.trim() ||
      !abusiveContext.trim()
    ) {
      setFormError("Fill in all required fields before saving.");
      return;
    }

    setSubmitting(true);
    setFormError(null);

    const variants = variantsInput
      .split(",")
      .map((v) => v.trim())
      .filter(Boolean);

    try {
      const created = await createSlang({
        term: term.trim(),
        variants,
        language: language.trim(),
        region: region.trim(),
        literal_meaning: literalMeaning.trim(),
        banter_context: banterContext.trim(),
        abusive_context: abusiveContext.trim(),
        default_risk: defaultRisk,
      });
      setEntries((prev) => [...prev, created]);
      resetForm();
      setShowAddForm(false);
    } catch (err: unknown) {
      setFormError(
        err instanceof Error ? err.message : "Could not save new slang entry."
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search term, variant, context..."
              className="w-64 rounded-md border border-slate-300 bg-white py-1.5 pl-8 pr-2.5 text-xs text-slate-800 placeholder:text-slate-400 focus:border-slate-500 focus:outline-none"
            />
          </div>

          <select
            value={languageFilter}
            onChange={(e) => setLanguageFilter(e.target.value)}
            aria-label="Filter by language"
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:border-slate-500 focus:outline-none"
          >
            {LANGUAGE_FILTER_OPTIONS.map((lang) => (
              <option key={lang} value={lang}>
                {lang === "all" ? "All locales" : lang}
              </option>
            ))}
          </select>

          <select
            value={riskFilter}
            onChange={(e) => setRiskFilter(e.target.value)}
            aria-label="Filter by risk level"
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:border-slate-500 focus:outline-none"
          >
            <option value="all">All risk levels</option>
            {RISK_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label.replace(/_/g, " ")}
              </option>
            ))}
          </select>

          <span className="font-mono text-xs tabular-nums text-slate-500">
            {filteredEntries.length} / {entries.length} entries
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            setShowAddForm((prev) => !prev);
            setFormError(null);
          }}
          className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
        >
          {showAddForm ? (
            <>
              <X className="h-3.5 w-3.5" />
              Close Form
            </>
          ) : (
            <>
              <Plus className="h-3.5 w-3.5" />
              Add Entry
            </>
          )}
        </button>
      </div>

      {/* Inline Add Entry Form */}
      {showAddForm && (
        <form
          onSubmit={handleCreate}
          className="rounded-lg border border-slate-200 bg-white p-4"
        >
          <div className="mb-3 flex items-center justify-between border-b border-slate-100 pb-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Add Dialect / Slang Entry
            </h3>
            <span className="text-xs text-slate-500">
              Appends to slang_kb.json and rebuilds the BM25 index.
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Term *
              </label>
              <input
                type="text"
                value={term}
                onChange={(e) => setTerm(e.target.value)}
                placeholder="e.g., jugadu"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Variants (comma-separated)
              </label>
              <input
                type="text"
                value={variantsInput}
                onChange={(e) => setVariantsInput(e.target.value)}
                placeholder="e.g., jugaadu, jgdu"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              />
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Language *
              </label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              >
                <option value="en-IN">en-IN</option>
                <option value="hi-EN">hi-EN</option>
                <option value="bn-EN">bn-EN</option>
                <option value="ta-EN">ta-EN</option>
              </select>
            </div>

            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Default Risk *
              </label>
              <select
                value={defaultRisk}
                onChange={(e) => setDefaultRisk(e.target.value)}
                className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              >
                {RISK_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="sm:col-span-2">
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Region *
              </label>
              <input
                type="text"
                value={region}
                onChange={(e) => setRegion(e.target.value)}
                placeholder="e.g., Pan-India / North"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              />
            </div>

            <div className="sm:col-span-2">
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Literal Meaning *
              </label>
              <input
                type="text"
                value={literalMeaning}
                onChange={(e) => setLiteralMeaning(e.target.value)}
                placeholder="Short English gloss"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              />
            </div>

            <div className="sm:col-span-2">
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Banter Context *
              </label>
              <textarea
                rows={2}
                value={banterContext}
                onChange={(e) => setBanterContext(e.target.value)}
                placeholder="When is this term benign or playful?"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              />
            </div>

            <div className="sm:col-span-2">
              <label className="mb-1 block text-xs font-medium text-slate-700">
                Abusive Context *
              </label>
              <textarea
                rows={2}
                value={abusiveContext}
                onChange={(e) => setAbusiveContext(e.target.value)}
                placeholder="When does this term indicate harassment or hate?"
                className="w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-xs text-slate-900 focus:border-slate-500 focus:outline-none"
              />
            </div>
          </div>

          {formError && (
            <p className="mt-3 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
              {formError}
            </p>
          )}

          <div className="mt-3 flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => {
                resetForm();
                setShowAddForm(false);
              }}
              className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="rounded-md bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800 disabled:bg-slate-400"
            >
              {submitting ? "Saving..." : "Save Entry"}
            </button>
          </div>
        </form>
      )}

      {/* Data Table */}
      <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
        {loading ? (
          <p className="p-6 text-xs text-slate-500">
            Loading slang knowledge base...
          </p>
        ) : loadError ? (
          <p className="p-6 text-xs text-rose-700">{loadError}</p>
        ) : filteredEntries.length === 0 ? (
          <p className="p-6 text-xs text-slate-500">
            No entries match the current search and filters.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
                <tr>
                  <th className="px-3.5 py-2.5">Term & Variants</th>
                  <th className="px-3.5 py-2.5">Language / Region</th>
                  <th className="px-3.5 py-2.5">Literal Meaning</th>
                  <th className="px-3.5 py-2.5">Banter Context</th>
                  <th className="px-3.5 py-2.5">Abusive Context</th>
                  <th className="px-3.5 py-2.5">Risk</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 align-top">
                {filteredEntries.map((entry) => (
                  <tr key={entry.id} className="hover:bg-slate-50/70">
                    <td className="w-44 px-3.5 py-3">
                      <div className="font-mono font-semibold text-slate-900">
                        {entry.term}
                      </div>
                      <div className="mt-0.5 font-mono text-[11px] text-slate-400">
                        {entry.id}
                      </div>
                      {entry.variants.length > 0 && (
                        <div className="mt-1.5 flex flex-wrap gap-1">
                          {entry.variants.map((variant) => (
                            <span
                              key={variant}
                              className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[10px] text-slate-600"
                            >
                              {variant}
                            </span>
                          ))}
                        </div>
                      )}
                    </td>
                    <td className="w-40 px-3.5 py-3">
                      <span className="inline-block rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-700">
                        {entry.language}
                      </span>
                      <div className="mt-1 text-slate-600">{entry.region}</div>
                    </td>
                    <td className="w-44 px-3.5 py-3 text-slate-700">
                      {entry.literal_meaning}
                    </td>
                    <td className="min-w-[200px] px-3.5 py-3 leading-relaxed text-slate-700">
                      {entry.banter_context}
                    </td>
                    <td className="min-w-[200px] px-3.5 py-3 leading-relaxed text-slate-700">
                      {entry.abusive_context}
                    </td>
                    <td className="w-36 whitespace-nowrap px-3.5 py-3">
                      <span
                        className={`inline-block rounded border px-2 py-0.5 text-[11px] font-medium ${getRiskClassName(
                          entry.default_risk
                        )}`}
                      >
                        {entry.default_risk.replace(/_/g, " ")}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
