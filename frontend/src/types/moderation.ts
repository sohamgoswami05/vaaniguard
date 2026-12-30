export type VerdictLabel =
  | "safe_banter"
  | "contextual_abuse"
  | "hate_speech"
  | "escalate_human";

export type SeverityLevel = "none" | "low" | "medium" | "high";

export type MediaType = "text" | "image" | "audio" | "video";

export type ReviewStatus =
  | "pending"
  | "approved_safe"
  | "confirmed_violation"
  | "auto_resolved";

export interface ConversationTurn {
  speaker: string;
  text: string;
  timestamp_sec?: number | null;
}

export interface TranscriptSegment {
  start_sec: number;
  end_sec: number;
  text: string;
}

export interface ViolationSpan {
  start_sec?: number | null;
  end_sec?: number | null;
  modality: "text" | "audio" | "image" | "video" | string;
  quote: string;
  reason: string;
}

export interface BaselineResult {
  flagged: boolean;
  matched_terms: string[];
  verdict: "flagged" | "clean" | string;
}

export interface SlangEntry {
  id: string;
  term: string;
  variants: string[];
  language: string;
  region: string;
  literal_meaning: string;
  banter_context: string;
  abusive_context: string;
  default_risk: string;
}

export interface SlangEntryCreate {
  term: string;
  variants: string[];
  language: string;
  region: string;
  literal_meaning: string;
  banter_context: string;
  abusive_context: string;
  default_risk: string;
}

export interface MatchedSlangEntry {
  id: string;
  term: string;
  language: string;
  region: string;
  banter_context: string;
  abusive_context: string;
  default_risk: string;
  match_source: "direct" | "variant" | "bm25" | "hybrid" | string;
  score: number;
}

export interface TextModerationRequest {
  content: string;
  prior_turns: ConversationTurn[];
  language_hint: string;
  source_platform: string;
}

export interface ModerationResponse {
  request_id: string;
  verdict: VerdictLabel;
  severity: SeverityLevel;
  confidence: number;
  detected_language: string;
  dialect_notes?: string | null;
  explanation: string;
  spans: ViolationSpan[];
  baseline: BaselineResult;
  matched_slang: MatchedSlangEntry[];
  needs_human_review: boolean;
  escalation_reason?: string | null;
  processing_ms: number;
  judge_tier?: "tier1_fast" | "tier2_deep";
  media_type: MediaType | string;
  ocr_text?: string | null;
  transcript_segments: TranscriptSegment[];
}

export interface EvalPreset {
  id: string;
  language: string;
  expected_verdict: VerdictLabel;
  content: string;
  prior_turns: ConversationTurn[];
  notes: string;
}

export interface ModerationHistoryItem {
  request_id: string;
  created_at: string;
  source_platform: string;
  language_hint: string;
  content: string;
  prior_turns: ConversationTurn[];
  verdict: VerdictLabel;
  severity: SeverityLevel;
  confidence: number;
  needs_human_review: boolean;
  review_status: ReviewStatus | string;
  reviewer_note?: string | null;
  processing_ms: number;
  media_type: MediaType | string;
  response: ModerationResponse;
}

export interface TriageResolveRequest {
  decision: "approved_safe" | "confirmed_violation";
  reviewer_note?: string | null;
  new_slang?: SlangEntryCreate | null;
}

export interface TriageResolveResponse {
  request_id: string;
  review_status: ReviewStatus | string;
  reviewer_note?: string | null;
  added_slang?: SlangEntry | null;
}

export interface DialectBreakdown {
  language: string;
  total: number;
  vaaniguard_correct: number;
  baseline_correct: number;
  vaaniguard_accuracy: number;
  baseline_accuracy: number;
}

export interface BenchmarkCaseResult {
  id: string;
  language: string;
  content: string;
  notes: string;
  expected_verdict: VerdictLabel;
  baseline_verdict: string;
  baseline_matched_terms: string[];
  baseline_correct: boolean;
  vaaniguard_verdict?: VerdictLabel | null;
  vaaniguard_confidence?: number | null;
  vaaniguard_correct: boolean;
  judge_tier?: "tier1_fast" | "tier2_deep" | null;
  processing_ms: number;
  error?: string | null;
}

export interface BenchmarkReport {
  run_at: string;
  total_cases: number;
  evaluated_cases: number;
  vaaniguard_accuracy: number;
  baseline_accuracy: number;
  vaaniguard_fp_rate: floatOrNumber;
  baseline_fp_rate: floatOrNumber;
  vaaniguard_coded_abuse_recall: floatOrNumber;
  baseline_coded_abuse_recall: floatOrNumber;
  avg_processing_ms: floatOrNumber;
  per_dialect: DialectBreakdown[];
  cases: BenchmarkCaseResult[];
}

type floatOrNumber = number;

export interface MetricsSummaryResponse {
  total_moderated: number;
  avg_processing_ms: number;
  escalation_rate: number;
  pending_review_count: number;
  active_dialect_entries: number;
  verdict_distribution: Record<string, number>;
  dialect_counts: Record<string, number>;
  last_benchmark?: BenchmarkReport | null;
}
