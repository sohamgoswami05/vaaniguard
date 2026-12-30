import { useEffect, useState } from "react";
import { Check, Copy } from "lucide-react";
import { API_BASE_URL, fetchHistory } from "../lib/api";
import type { ModerationResponse } from "../types/moderation";

const ENDPOINTS = [
  {
    method: "POST",
    path: "/api/v1/moderate/text",
    description:
      "Evaluate text or comment with prior conversation turns and hybrid slang RAG.",
  },
  {
    method: "POST",
    path: "/api/v1/moderate/media",
    description:
      "Multipart upload for image/meme, audio (Whisper ASR), or video (ffmpeg keyframes + ASR).",
  },
  {
    method: "GET",
    path: "/api/v1/triage?status=pending",
    description:
      "List borderline or escalated cases awaiting human Trust & Safety review.",
  },
  {
    method: "POST",
    path: "/api/v1/triage/{request_id}/resolve",
    description:
      "Resolve a queued case and optionally append a regional term to slang_kb.json.",
  },
  {
    method: "GET",
    path: "/api/v1/metrics/summary",
    description:
      "Operational summary from SQLite plus the latest cached benchmark report.",
  },
  {
    method: "POST",
    path: "/api/v1/benchmark/run",
    description:
      "Execute eval_suite.json through both keyword baseline and VaaniGuard judge.",
  },
  {
    method: "GET / POST",
    path: "/api/v1/slang",
    description:
      "List all dialect entries or append a validated entry and rebuild the BM25 index.",
  },
];

const FALLBACK_SCHEMA_PREVIEW = {
  request_id: "vg_example",
  verdict: "safe_banter",
  severity: "none",
  confidence: 0.96,
  detected_language: "en-IN",
  dialect_notes: "Indian English gaming intensifier used positively.",
  explanation: "Contextual praise rather than targeted hostility.",
  spans: [],
  baseline: {
    flagged: true,
    matched_terms: ["bloody", "mental"],
    verdict: "flagged",
  },
  matched_slang: [],
  needs_human_review: false,
  escalation_reason: null,
  processing_ms: 820,
  media_type: "text",
  ocr_text: null,
  transcript_segments: [],
};

export default function ApiWebhooks() {
  const [snippetTab, setSnippetTab] = useState<"curl_text" | "curl_media" | "python">(
    "curl_text"
  );
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [latestPayload, setLatestPayload] =
    useState<ModerationResponse | null>(null);

  useEffect(() => {
    let active = true;
    fetchHistory(1)
      .then((items) => {
        if (!active) return;
        if (items.length > 0) {
          setLatestPayload(items[0].response);
        }
      })
      .catch(() => {
        // Keep schema preview
      });
    return () => {
      active = false;
    };
  }, []);

  const snippets: Record<"curl_text" | "curl_media" | "python", string> = {
    curl_text: `curl -X POST "${API_BASE_URL}/api/v1/moderate/text" \\
  -H "Content-Type: application/json" \\
  -d '{
    "content": "Bro that sniper shot was bloody mental, absolute cinema!",
    "prior_turns": [{"speaker": "Viewer1", "text": "Wait watch this 1v3 clutch"}],
    "language_hint": "en-IN",
    "source_platform": "livestream_chat"
  }'`,
    curl_media: `curl -X POST "${API_BASE_URL}/api/v1/moderate/media" \\
  -F "file=@clip.mp4" \\
  -F "media_type=video" \\
  -F "language_hint=hi-EN" \\
  -F "source_platform=short_video_comment"`,
    python: `import httpx

resp = httpx.post(
    "${API_BASE_URL}/api/v1/moderate/text",
    json={
        "content": "Look at these ch@pri people ruining the entire city.",
        "prior_turns": [],
        "language_hint": "hi-EN",
        "source_platform": "community_thread",
    },
    timeout=30.0,
)
resp.raise_for_status()
data = resp.json()
print(data["verdict"], data["confidence"], data["baseline"]["verdict"])`,
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  const payloadJson = JSON.stringify(
    latestPayload ?? FALLBACK_SCHEMA_PREVIEW,
    null,
    2
  );

  return (
    <div className="space-y-5">
      {/* Base URL & Endpoints */}
      <section className="rounded-lg border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              REST API Endpoints
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Base URL configured via VITE_API_URL.
            </p>
          </div>
          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-xs text-slate-700">
            {API_BASE_URL}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
            <thead className="bg-slate-50 text-[11px] font-semibold uppercase tracking-wide text-slate-600">
              <tr>
                <th className="w-28 px-4 py-2.5">Method</th>
                <th className="px-4 py-2.5">Path</th>
                <th className="px-4 py-2.5">Purpose</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {ENDPOINTS.map((ep) => (
                <tr key={ep.path}>
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono text-[11px] font-semibold text-slate-800">
                    {ep.method}
                  </td>
                  <td className="whitespace-nowrap px-4 py-2.5 font-mono text-slate-900">
                    {ep.path}
                  </td>
                  <td className="px-4 py-2.5 text-slate-600">
                    {ep.description}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Code Snippets & Live Payload Preview */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <section className="rounded-lg border border-slate-200 bg-white lg:col-span-6">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-2.5">
            <div className="flex items-center gap-1.5">
              {[
                { id: "curl_text" as const, label: "curl (text)" },
                { id: "curl_media" as const, label: "curl (media)" },
                { id: "python" as const, label: "Python httpx" },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setSnippetTab(tab.id)}
                  className={`rounded border px-2 py-1 text-[11px] font-medium ${
                    snippetTab === tab.id
                      ? "border-slate-900 bg-slate-900 text-white"
                      : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => handleCopy(snippetTab, snippets[snippetTab])}
              className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
            >
              {copiedId === snippetTab ? (
                <>
                  <Check className="h-3 w-3 text-emerald-700" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  Copy
                </>
              )}
            </button>
          </div>
          <pre className="max-h-96 overflow-auto bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-800">
            {snippets[snippetTab]}
          </pre>
        </section>

        <section className="min-w-0 rounded-lg border border-slate-200 bg-white lg:col-span-6">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2.5">
            <h3 className="text-xs font-semibold text-slate-800">
              {latestPayload
                ? `Latest Webhook Payload (${latestPayload.request_id})`
                : "Response Schema Example"}
            </h3>
            <button
              type="button"
              onClick={() => handleCopy("payload", payloadJson)}
              className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
            >
              {copiedId === "payload" ? (
                <>
                  <Check className="h-3 w-3 text-emerald-700" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  Copy
                </>
              )}
            </button>
          </div>
          <pre className="max-h-96 overflow-auto overflow-x-auto whitespace-pre-wrap break-words bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-800">
            {payloadJson}
          </pre>
        </section>
      </div>
    </div>
  );
}
