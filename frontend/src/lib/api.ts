import type {
  BenchmarkReport,
  ConversationTurn,
  EvalPreset,
  MediaType,
  MetricsSummaryResponse,
  ModerationHistoryItem,
  ModerationResponse,
  SlangEntry,
  SlangEntryCreate,
  TextModerationRequest,
  TriageResolveRequest,
  TriageResolveResponse,
} from "../types/moderation";

export const API_BASE_URL =
  import.meta.env.VITE_API_URL || "http://localhost:8000";

async function parseErrorMessage(res: Response): Promise<string> {
  try {
    const data = (await res.json()) as { detail?: unknown };
    if (typeof data?.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      return data.detail
        .map((item) =>
          typeof item === "object" && item !== null && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item)
        )
        .join("; ");
    }
  } catch {
    // Fall back to status text
  }
  return `Request failed (${res.status} ${res.statusText})`;
}

async function requestJson<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return (await res.json()) as T;
}

export function fetchPresets(): Promise<EvalPreset[]> {
  return requestJson<EvalPreset[]>("/api/v1/presets");
}

export function moderateText(
  payload: TextModerationRequest
): Promise<ModerationResponse> {
  return requestJson<ModerationResponse>("/api/v1/moderate/text", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export interface MediaModerationParams {
  file: File;
  mediaType: Exclude<MediaType, "text">;
  caption?: string;
  priorTurns: ConversationTurn[];
  languageHint: string;
  sourcePlatform: string;
}

export async function moderateMedia(
  params: MediaModerationParams
): Promise<ModerationResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("media_type", params.mediaType);
  form.append("caption", params.caption ?? "");
  form.append("prior_turns_json", JSON.stringify(params.priorTurns));
  form.append("language_hint", params.languageHint);
  form.append("source_platform", params.sourcePlatform);

  const res = await fetch(`${API_BASE_URL}/api/v1/moderate/media`, {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    throw new Error(await parseErrorMessage(res));
  }
  return (await res.json()) as ModerationResponse;
}

export function fetchHistory(limit = 25): Promise<ModerationHistoryItem[]> {
  return requestJson<ModerationHistoryItem[]>(
    `/api/v1/history?limit=${encodeURIComponent(String(limit))}`
  );
}

export function fetchSlang(): Promise<SlangEntry[]> {
  return requestJson<SlangEntry[]>("/api/v1/slang");
}

export function createSlang(payload: SlangEntryCreate): Promise<SlangEntry> {
  return requestJson<SlangEntry>("/api/v1/slang", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchTriageQueue(
  status = "pending",
  limit = 100
): Promise<ModerationHistoryItem[]> {
  return requestJson<ModerationHistoryItem[]>(
    `/api/v1/triage?status=${encodeURIComponent(status)}&limit=${encodeURIComponent(
      String(limit)
    )}`
  );
}

export function resolveTriageItem(
  requestId: string,
  payload: TriageResolveRequest
): Promise<TriageResolveResponse> {
  return requestJson<TriageResolveResponse>(
    `/api/v1/triage/${encodeURIComponent(requestId)}/resolve`,
    {
      method: "POST",
      body: JSON.stringify(payload),
    }
  );
}

export function fetchMetricsSummary(): Promise<MetricsSummaryResponse> {
  return requestJson<MetricsSummaryResponse>("/api/v1/metrics/summary");
}

export function runBenchmarkSuite(): Promise<BenchmarkReport> {
  return requestJson<BenchmarkReport>("/api/v1/benchmark/run", {
    method: "POST",
  });
}
