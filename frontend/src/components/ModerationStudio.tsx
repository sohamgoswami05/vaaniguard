import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  FileAudio,
  FileImage,
  FileVideo,
  MessageSquare,
  Plus,
  Trash2,
  Upload,
} from "lucide-react";
import {
  fetchHistory,
  fetchPresets,
  moderateMedia,
  moderateText,
} from "../lib/api";
import { compressImageForUpload } from "../lib/imageResize";
import type {
  ConversationTurn,
  EvalPreset,
  MediaType,
  ModerationHistoryItem,
  ModerationResponse,
  SeverityLevel,
  VerdictLabel,
} from "../types/moderation";

interface ModerationStudioProps {
  onQueueChanged?: () => void;
}

const MODE_OPTIONS: {
  id: MediaType;
  label: string;
  icon: typeof MessageSquare;
  accept?: string;
  hint?: string;
}[] = [
  { id: "text", label: "Text & Chat", icon: MessageSquare },
  {
    id: "image",
    label: "Image / Meme",
    icon: FileImage,
    accept: "image/png,image/jpeg,image/webp,image/gif",
    hint: "PNG, JPEG, WebP, or GIF (max 25 MB)",
  },
  {
    id: "audio",
    label: "Audio",
    icon: FileAudio,
    accept: "audio/mpeg,audio/wav,audio/mp4,audio/ogg,audio/webm,audio/flac",
    hint: "WAV, MP3, M4A, OGG, WebM, or FLAC (max 25 MB)",
  },
  {
    id: "video",
    label: "Video",
    icon: FileVideo,
    accept: "video/mp4,video/webm,video/quicktime",
    hint: "MP4, WebM, or MOV (max 25 MB; requires ffmpeg on backend)",
  },
];

const LANGUAGE_OPTIONS = [
  { value: "en-IN", label: "en-IN (Indian English)" },
  { value: "hi-EN", label: "hi-EN (Hinglish)" },
  { value: "bn-EN", label: "bn-EN (Benglish)" },
  { value: "ta-EN", label: "ta-EN (Tanglish)" },
];

const PLATFORM_OPTIONS = [
  { value: "livestream_chat", label: "livestream_chat" },
  { value: "short_video_comment", label: "short_video_comment" },
  { value: "community_thread", label: "community_thread" },
];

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

const SEVERITY_STYLES: Record<SeverityLevel, string> = {
  none: "bg-slate-50 text-slate-600 border-slate-200",
  low: "bg-slate-50 text-slate-700 border-slate-300",
  medium: "bg-amber-50 text-amber-800 border-amber-200",
  high: "bg-rose-50 text-rose-800 border-rose-200",
};

function formatTimestamp(sec?: number | null): string {
  if (sec === null || sec === undefined || Number.isNaN(sec)) return "--:--";
  const clamped = Math.max(0, Math.floor(sec));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
}

function getComparisonOutcome(res: ModerationResponse): {
  label: string;
  className: string;
  detail: string;
} {
  const baselineFlagged = res.baseline.flagged;
  const verdict = res.verdict;

  if (verdict === "escalate_human") {
    return {
      label: "Escalated for human review",
      className: "bg-amber-50 text-amber-800 border-amber-200",
      detail:
        "Ambiguous or borderline context cannot be safely auto-resolved by keyword rules alone.",
    };
  }
  if (baselineFlagged && verdict === "safe_banter") {
    return {
      label: "False positive avoided",
      className: "bg-emerald-50 text-emerald-800 border-emerald-200",
      detail:
        "Static keyword filter flagged this item, while context evaluation identified benign usage.",
    };
  }
  if (
    !baselineFlagged &&
    (verdict === "contextual_abuse" || verdict === "hate_speech")
  ) {
    return {
      label: "Coded abuse caught",
      className: "bg-rose-50 text-rose-800 border-rose-200",
      detail:
        "Static keyword filter missed this item, while context and multimodal evaluation detected a violation.",
    };
  }
  if (
    baselineFlagged &&
    (verdict === "contextual_abuse" || verdict === "hate_speech")
  ) {
    return {
      label: "Violation confirmed",
      className: "bg-slate-100 text-slate-800 border-slate-300",
      detail:
        "Both static keyword filter and context judge flagged this item as policy-violating.",
    };
  }
  return {
    label: "Clean agreement",
    className: "bg-slate-50 text-slate-700 border-slate-200",
    detail:
      "Both static keyword filter and context judge classified this item as benign.",
  };
}

function formatRiskBadge(risk: string): string {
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

export default function ModerationStudio({
  onQueueChanged,
}: ModerationStudioProps) {
  const [mode, setMode] = useState<MediaType>("text");
  const [presets, setPresets] = useState<EvalPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [presetsError, setPresetsError] = useState<string | null>(null);

  const [languageHint, setLanguageHint] = useState<string>("en-IN");
  const [sourcePlatform, setSourcePlatform] =
    useState<string>("livestream_chat");
  const [priorTurns, setPriorTurns] = useState<ConversationTurn[]>([]);
  const [content, setContent] = useState<string>("");
  const [caption, setCaption] = useState<string>("");

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [result, setResult] = useState<ModerationResponse | null>(null);

  const [history, setHistory] = useState<ModerationHistoryItem[]>([]);
  const [jsonOpen, setJsonOpen] = useState<boolean>(false);
  const [copiedJson, setCopiedJson] = useState<boolean>(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadHistory = async () => {
    try {
      const items = await fetchHistory(8);
      setHistory(items);
    } catch {
      // Non-fatal
    }
  };

  useEffect(() => {
    let active = true;
    fetchPresets()
      .then((data) => {
        if (!active) return;
        setPresets(data);
        setPresetsError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setPresetsError(
          err instanceof Error ? err.message : "Failed to load presets."
        );
      });

    fetchHistory(8)
      .then((data) => {
        if (!active) return;
        setHistory(data);
      })
      .catch(() => {
        // Leave empty if unreachable
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const clearSelectedFile = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleModeSwitch = (nextMode: MediaType) => {
    if (nextMode === mode) return;
    setMode(nextMode);
    setSubmitError(null);
    clearSelectedFile();
  };

  const assignFile = (file: File | null) => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSubmitError(null);
    if (!file) {
      setSelectedFile(null);
      setPreviewUrl(null);
      return;
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const applyPreset = (presetId: string) => {
    setSelectedPresetId(presetId);
    setSubmitError(null);
    const preset = presets.find((p) => p.id === presetId);
    if (!preset) return;
    setMode("text");
    setLanguageHint(preset.language);
    setContent(preset.content);
    setPriorTurns(preset.prior_turns.map((t) => ({ ...t })));
  };

  const handleAddTurn = () => {
    setPriorTurns((prev) => [...prev, { speaker: "", text: "" }]);
  };

  const handleUpdateTurn = (
    index: number,
    field: "speaker" | "text",
    value: string
  ) => {
    setPriorTurns((prev) =>
      prev.map((turn, idx) =>
        idx === index ? { ...turn, [field]: value } : turn
      )
    );
  };

  const handleRemoveTurn = (index: number) => {
    setPriorTurns((prev) => prev.filter((_, idx) => idx !== index));
  };

  const handleSeekMedia = (startSec?: number | null) => {
    if (startSec === null || startSec === undefined || Number.isNaN(startSec)) {
      return;
    }
    const target = Math.max(0, startSec);
    if (mode === "audio" && audioRef.current) {
      audioRef.current.currentTime = target;
      audioRef.current.play().catch(() => {
        // User gesture policy may pause autoplay
      });
    } else if (mode === "video" && videoRef.current) {
      videoRef.current.currentTime = target;
      videoRef.current.play().catch(() => {
        // User gesture policy may pause autoplay
      });
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitError(null);

    const cleanedTurns = priorTurns
      .map((t) => ({
        speaker: t.speaker.trim() || "Participant",
        text: t.text.trim(),
        timestamp_sec: t.timestamp_sec ?? null,
      }))
      .filter((t) => t.text.length > 0);

    if (mode === "text") {
      const trimmedContent = content.trim();
      if (!trimmedContent) {
        setSubmitError("Enter a message to evaluate.");
        return;
      }
      setIsSubmitting(true);
      try {
        const response = await moderateText({
          content: trimmedContent,
          prior_turns: cleanedTurns,
          language_hint: languageHint,
          source_platform: sourcePlatform,
        });
        setResult(response);
        setCopiedJson(false);
        await loadHistory();
        onQueueChanged?.();
      } catch (err: unknown) {
        setSubmitError(
          err instanceof Error
            ? err.message
            : "Moderation request failed. Verify the backend is running."
        );
      } finally {
        setIsSubmitting(false);
      }
      return;
    }

    if (!selectedFile) {
      setSubmitError(`Select or drop a ${mode} file to evaluate.`);
      return;
    }

    setIsSubmitting(true);
    try {
      const uploadFile =
        mode === "image"
          ? await compressImageForUpload(selectedFile, 768, 0.82)
          : selectedFile;
      const response = await moderateMedia({
        file: uploadFile,
        mediaType: mode,
        caption: mode === "image" ? caption.trim() : "",
        priorTurns: cleanedTurns,
        languageHint,
        sourcePlatform,
      });
      setResult(response);
      setCopiedJson(false);
      await loadHistory();
      onQueueChanged?.();
    } catch (err: unknown) {
      setSubmitError(
        err instanceof Error
          ? err.message
          : "Multimodal moderation failed. Verify backend and API keys."
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleLoadHistoryItem = (item: ModerationHistoryItem) => {
    setSelectedPresetId("");
    setLanguageHint(item.language_hint);
    setSourcePlatform(item.source_platform);
    setPriorTurns(item.prior_turns.map((t) => ({ ...t })));
    if (item.media_type === "text") {
      setMode("text");
      setContent(item.content);
    }
    setResult(item.response);
    setSubmitError(null);
    setCopiedJson(false);
  };

  const handleCopyJson = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(result, null, 2));
      setCopiedJson(true);
      setTimeout(() => setCopiedJson(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  };

  const activeModeMeta = MODE_OPTIONS.find((m) => m.id === mode)!;
  const selectedPreset = presets.find((p) => p.id === selectedPresetId);
  const verdictMeta = result ? VERDICT_META[result.verdict] : null;
  const comparison = result ? getComparisonOutcome(result) : null;
  const canSeekPlayer =
    (mode === "audio" && Boolean(previewUrl)) ||
    (mode === "video" && Boolean(previewUrl));

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Left Column: Input & Context Composer */}
      <section className="space-y-4 lg:col-span-5">
        <form
          onSubmit={handleSubmit}
          className="rounded-lg border border-slate-200 bg-white"
        >
          {/* Segmented Mode Switcher */}
          <div className="border-b border-slate-200 px-3 pt-3 pb-2.5">
            <div className="grid grid-cols-4 gap-1 rounded-md border border-slate-200 bg-slate-50 p-1">
              {MODE_OPTIONS.map(({ id, label, icon: Icon }) => {
                const isActive = mode === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => handleModeSwitch(id)}
                    className={`flex items-center justify-center gap-1.5 rounded px-2 py-1.5 text-[11px] font-medium transition-colors ${
                      isActive
                        ? "border border-slate-200 bg-white text-slate-900"
                        : "border border-transparent text-slate-500 hover:text-slate-800"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5 shrink-0" />
                    <span className="truncate">{label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-4 p-4">
            {/* Preset Selector (Text Mode) */}
            {mode === "text" && (
              <div>
                <label
                  htmlFor="preset-select"
                  className="mb-1.5 block text-xs font-medium text-slate-700"
                >
                  Evaluation Preset
                </label>
                <select
                  id="preset-select"
                  value={selectedPresetId}
                  onChange={(e) => applyPreset(e.target.value)}
                  className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:border-slate-500 focus:outline-none"
                >
                  <option value="">Select a test scenario...</option>
                  {presets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.id} [{preset.language}] — {preset.expected_verdict}
                    </option>
                  ))}
                </select>
                {presetsError && (
                  <p className="mt-1 text-xs text-rose-700">{presetsError}</p>
                )}
                {selectedPreset && (
                  <p className="mt-1.5 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-600">
                    {selectedPreset.notes}
                  </p>
                )}
              </div>
            )}

            {/* Language & Platform */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="language-select"
                  className="mb-1.5 block text-xs font-medium text-slate-700"
                >
                  Language Hint
                </label>
                <select
                  id="language-select"
                  value={languageHint}
                  onChange={(e) => setLanguageHint(e.target.value)}
                  className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:border-slate-500 focus:outline-none"
                >
                  {LANGUAGE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label
                  htmlFor="platform-select"
                  className="mb-1.5 block text-xs font-medium text-slate-700"
                >
                  Source Channel
                </label>
                <select
                  id="platform-select"
                  value={sourcePlatform}
                  onChange={(e) => setSourcePlatform(e.target.value)}
                  className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-mono text-xs text-slate-800 focus:border-slate-500 focus:outline-none"
                >
                  {PLATFORM_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {/* Prior Conversation Turns */}
            <div>
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-xs font-medium text-slate-700">
                  Prior Conversation Context
                </span>
                <button
                  type="button"
                  onClick={handleAddTurn}
                  className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                >
                  <Plus className="h-3 w-3" />
                  Add turn
                </button>
              </div>

              {priorTurns.length === 0 ? (
                <div className="rounded-md border border-dashed border-slate-300 bg-slate-50 px-3 py-2 text-xs text-slate-500">
                  No prior turns attached. Item will be evaluated standalone.
                </div>
              ) : (
                <div className="space-y-2">
                  {priorTurns.map((turn, idx) => (
                    <div
                      key={idx}
                      className="flex items-start gap-2 rounded-md border border-slate-200 bg-slate-50 p-2"
                    >
                      <div className="grid flex-1 grid-cols-1 gap-1.5 sm:grid-cols-3">
                        <input
                          type="text"
                          value={turn.speaker}
                          onChange={(e) =>
                            handleUpdateTurn(idx, "speaker", e.target.value)
                          }
                          placeholder="Speaker"
                          className="rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800 focus:border-slate-500 focus:outline-none"
                        />
                        <input
                          type="text"
                          value={turn.text}
                          onChange={(e) =>
                            handleUpdateTurn(idx, "text", e.target.value)
                          }
                          placeholder="Turn message"
                          className="rounded border border-slate-300 bg-white px-2 py-1 text-xs text-slate-800 focus:border-slate-500 focus:outline-none sm:col-span-2"
                        />
                      </div>
                      <button
                        type="button"
                        onClick={() => handleRemoveTurn(idx)}
                        aria-label="Remove turn"
                        className="mt-0.5 rounded p-1 text-slate-400 hover:bg-slate-200 hover:text-slate-700"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Text Area OR Media Dropzone */}
            {mode === "text" ? (
              <div>
                <label
                  htmlFor="primary-message"
                  className="mb-1.5 block text-xs font-medium text-slate-700"
                >
                  Primary Message
                </label>
                <textarea
                  id="primary-message"
                  rows={4}
                  value={content}
                  onChange={(e) => {
                    setContent(e.target.value);
                    if (selectedPresetId) {
                      setSelectedPresetId("");
                    }
                  }}
                  placeholder="Paste comment, chat line, or code-mixed utterance to evaluate..."
                  className="w-full resize-y rounded-md border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-500 focus:outline-none"
                />
              </div>
            ) : (
              <div className="space-y-3">
                <div>
                  <span className="mb-1.5 block text-xs font-medium text-slate-700">
                    Upload {activeModeMeta.label}
                  </span>
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      const file = e.dataTransfer.files?.[0] ?? null;
                      assignFile(file);
                    }}
                    className={`rounded-md border border-dashed px-4 py-5 text-center transition-colors ${
                      isDragging
                        ? "border-emerald-600 bg-emerald-50/40"
                        : "border-slate-300 bg-slate-50"
                    }`}
                  >
                    <Upload className="mx-auto h-5 w-5 text-slate-400" />
                    <p className="mt-2 text-xs text-slate-700">
                      Drag and drop a file here, or{" "}
                      <button
                        type="button"
                        onClick={() => fileInputRef.current?.click()}
                        className="font-medium text-emerald-700 underline hover:text-emerald-800"
                      >
                        browse
                      </button>
                    </p>
                    <p className="mt-1 text-[11px] text-slate-500">
                      {activeModeMeta.hint}
                    </p>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept={activeModeMeta.accept}
                      className="hidden"
                      onChange={(e) => assignFile(e.target.files?.[0] ?? null)}
                    />
                  </div>
                </div>

                {selectedFile && previewUrl && (
                  <div className="rounded-md border border-slate-200 bg-white p-2.5">
                    <div className="mb-2 flex items-center justify-between gap-2 text-xs">
                      <span className="truncate font-mono text-slate-700">
                        {selectedFile.name}
                      </span>
                      <div className="flex shrink-0 items-center gap-2">
                        <span className="font-mono text-[11px] tabular-nums text-slate-500">
                          {(selectedFile.size / 1024).toFixed(1)} KB
                        </span>
                        <button
                          type="button"
                          onClick={clearSelectedFile}
                          className="rounded border border-slate-200 px-1.5 py-0.5 text-[11px] text-slate-600 hover:bg-slate-50"
                        >
                          Remove
                        </button>
                      </div>
                    </div>

                    {mode === "image" && (
                      <img
                        src={previewUrl}
                        alt="Uploaded preview"
                        className="max-h-60 w-full rounded border border-slate-200 bg-slate-50 object-contain"
                      />
                    )}
                    {mode === "audio" && (
                      <audio
                        ref={audioRef}
                        src={previewUrl}
                        controls
                        className="w-full"
                      />
                    )}
                    {mode === "video" && (
                      <video
                        ref={videoRef}
                        src={previewUrl}
                        controls
                        className="max-h-64 w-full rounded border border-slate-200 bg-black"
                      />
                    )}
                  </div>
                )}

                {mode === "image" && (
                  <div>
                    <label
                      htmlFor="image-caption"
                      className="mb-1.5 block text-xs font-medium text-slate-700"
                    >
                      Optional Post Caption
                    </label>
                    <input
                      id="image-caption"
                      type="text"
                      value={caption}
                      onChange={(e) => setCaption(e.target.value)}
                      placeholder="Caption or comment posted alongside this meme..."
                      className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-slate-500 focus:outline-none"
                    />
                  </div>
                )}
              </div>
            )}

            {submitError && (
              <div className="flex items-start gap-2 rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                <span>{submitError}</span>
              </div>
            )}

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => {
                  setSelectedPresetId("");
                  setContent("");
                  setCaption("");
                  setPriorTurns([]);
                  clearSelectedFile();
                  setSubmitError(null);
                }}
                className="rounded-md border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Clear
              </button>
              <button
                type="submit"
                disabled={isSubmitting}
                className="rounded-md bg-emerald-700 px-4 py-2 text-xs font-medium text-white hover:bg-emerald-800 disabled:cursor-not-allowed disabled:bg-slate-400"
              >
                {isSubmitting ? "Evaluating..." : "Run Moderation"}
              </button>
            </div>
          </div>
        </form>

        {/* Recent persisted runs */}
        <div className="rounded-lg border border-slate-200 bg-white">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-2.5">
            <h3 className="text-xs font-semibold text-slate-800">
              Recent Evaluations
            </h3>
            <span className="font-mono text-[11px] tabular-nums text-slate-500">
              {history.length}
            </span>
          </div>
          {history.length === 0 ? (
            <p className="px-4 py-3 text-xs text-slate-500">
              No persisted moderation runs yet.
            </p>
          ) : (
            <ul className="divide-y divide-slate-100">
              {history.map((item) => {
                const meta = VERDICT_META[item.verdict];
                const isSelected = result?.request_id === item.request_id;
                return (
                  <li key={item.request_id}>
                    <button
                      type="button"
                      onClick={() => handleLoadHistoryItem(item)}
                      className={`flex w-full items-center justify-between gap-3 px-4 py-2.5 text-left text-xs hover:bg-slate-50 ${
                        isSelected ? "bg-slate-50" : "bg-white"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-medium text-slate-800">
                          {item.content}
                        </p>
                        <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                          {item.request_id} · {item.media_type} ·{" "}
                          {item.language_hint}
                        </p>
                      </div>
                      <span
                        className={`shrink-0 rounded border px-1.5 py-0.5 text-[11px] font-medium ${meta.className}`}
                      >
                        {meta.label}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </section>

      {/* Right Column: Verdict & Audit Inspector */}
      <section className="lg:col-span-7">
        {!result ? (
          <div className="flex h-full min-h-[380px] flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center">
            <h2 className="text-sm font-semibold text-slate-800">
              Verdict & Audit Inspector
            </h2>
            <p className="mt-1 max-w-sm text-xs text-slate-500">
              Submit text, an image/meme, audio, or video on the left to inspect
              context-aware scoring, extracted OCR/ASR evidence, and baseline
              comparison.
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            {/* Verdict Header Card */}
            <div className="rounded-lg border border-slate-200 bg-white">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-4 py-3">
                <div className="flex flex-wrap items-center gap-2">
                  {verdictMeta && (
                    <span
                      className={`inline-flex items-center rounded border px-2.5 py-1 text-xs font-semibold ${verdictMeta.className}`}
                    >
                      {verdictMeta.label}
                    </span>
                  )}
                  <span
                    className={`inline-flex items-center rounded border px-2 py-0.5 text-xs font-medium capitalize ${
                      SEVERITY_STYLES[result.severity]
                    }`}
                  >
                    Severity: {result.severity}
                  </span>
                  <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-600">
                    {result.media_type}
                  </span>
                </div>

                <div className="flex items-center gap-4 text-xs">
                  <div className="text-right">
                    <span className="block text-[11px] text-slate-500">
                      Confidence
                    </span>
                    <span className="font-mono text-sm font-semibold tabular-nums text-slate-900">
                      {(result.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="border-l border-slate-200 pl-4 text-right">
                    <span className="block text-[11px] text-slate-500">
                      Latency
                    </span>
                    <span className="font-mono text-xs tabular-nums text-slate-700">
                      {result.processing_ms} ms
                    </span>
                  </div>
                  {result.judge_tier && (
                    <div className="border-l border-slate-200 pl-4 text-right">
                      <span className="block text-[11px] text-slate-500">
                        Engine
                      </span>
                      <span className="inline-block rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-700">
                        {result.judge_tier === "tier1_fast"
                          ? "Tier 1 (Fast)"
                          : "Tier 2 (Deep)"}
                      </span>
                    </div>
                  )}
                  <div className="border-l border-slate-200 pl-4 text-right">
                    <span className="block text-[11px] text-slate-500">
                      Request ID
                    </span>
                    <span className="font-mono text-xs text-slate-700">
                      {result.request_id}
                    </span>
                  </div>
                </div>
              </div>

              {result.needs_human_review && (
                <div className="border-b border-amber-200 bg-amber-50 px-4 py-2.5 text-xs text-amber-900">
                  <span className="font-semibold">Human review required: </span>
                  {result.escalation_reason ||
                    "Routed to Escalation Queue due to borderline context."}
                </div>
              )}

              {/* Reasoning & Multimodal Evidence */}
              <div className="space-y-4 p-4">
                <div>
                  <div className="mb-1 flex items-center justify-between">
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Analyst Reasoning
                    </h3>
                    <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[11px] text-slate-600">
                      Detected: {result.detected_language}
                    </span>
                  </div>
                  <p className="text-sm leading-relaxed text-slate-800">
                    {result.explanation}
                  </p>
                </div>

                {result.dialect_notes && (
                  <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2.5">
                    <h4 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Dialect Notes
                    </h4>
                    <p className="mt-1 text-xs leading-relaxed text-slate-700">
                      {result.dialect_notes}
                    </p>
                  </div>
                )}

                {result.ocr_text && (
                  <div className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2.5">
                    <h4 className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Extracted On-Screen Text (OCR)
                    </h4>
                    <p className="mt-1 font-mono text-xs whitespace-pre-wrap text-slate-800">
                      {result.ocr_text}
                    </p>
                  </div>
                )}

                {/* Violation Spans */}
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Highlighted Offending Spans
                  </h3>
                  {result.spans.length === 0 ? (
                    <p className="rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-500">
                      No offending spans extracted.
                    </p>
                  ) : (
                    <div className="overflow-x-auto rounded-md border border-slate-200">
                      <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                        <thead className="bg-slate-50 text-[11px] font-medium text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Modality</th>
                            <th className="px-3 py-2">Timestamp</th>
                            <th className="px-3 py-2">Verbatim Quote / Cue</th>
                            <th className="px-3 py-2">Reason</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 bg-white">
                          {result.spans.map((span, idx) => {
                            const hasTime =
                              span.start_sec !== null &&
                              span.start_sec !== undefined;
                            return (
                              <tr key={`${span.quote}-${idx}`}>
                                <td className="px-3 py-2 font-mono text-[11px] text-slate-500">
                                  {span.modality}
                                </td>
                                <td className="whitespace-nowrap px-3 py-2 font-mono text-[11px] tabular-nums">
                                  {hasTime ? (
                                    canSeekPlayer ? (
                                      <button
                                        type="button"
                                        onClick={() =>
                                          handleSeekMedia(span.start_sec)
                                        }
                                        className="rounded border border-slate-300 bg-slate-50 px-1.5 py-0.5 text-slate-800 hover:bg-slate-100"
                                      >
                                        {formatTimestamp(span.start_sec)}
                                        {span.end_sec !== null &&
                                        span.end_sec !== undefined
                                          ? ` - ${formatTimestamp(span.end_sec)}`
                                          : ""}
                                      </button>
                                    ) : (
                                      <span className="text-slate-600">
                                        {formatTimestamp(span.start_sec)}
                                        {span.end_sec !== null &&
                                        span.end_sec !== undefined
                                          ? ` - ${formatTimestamp(span.end_sec)}`
                                          : ""}
                                      </span>
                                    )
                                  ) : (
                                    <span className="text-slate-400">--</span>
                                  )}
                                </td>
                                <td className="px-3 py-2 font-medium text-rose-800">
                                  &ldquo;{span.quote}&rdquo;
                                </td>
                                <td className="px-3 py-2 text-slate-700">
                                  {span.reason}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>

                {/* Synchronized Transcript Segments */}
                {result.transcript_segments.length > 0 && (
                  <div>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                      Timestamped Transcript (ASR)
                    </h3>
                    <div className="max-h-56 overflow-y-auto rounded-md border border-slate-200">
                      <ul className="divide-y divide-slate-100 text-xs">
                        {result.transcript_segments.map((seg, idx) => (
                          <li
                            key={`${seg.start_sec}-${idx}`}
                            className="flex items-start gap-3 px-3 py-2"
                          >
                            {canSeekPlayer ? (
                              <button
                                type="button"
                                onClick={() => handleSeekMedia(seg.start_sec)}
                                className="shrink-0 rounded border border-slate-300 bg-slate-50 px-1.5 py-0.5 font-mono text-[11px] tabular-nums text-slate-700 hover:bg-slate-100"
                              >
                                {formatTimestamp(seg.start_sec)} -{" "}
                                {formatTimestamp(seg.end_sec)}
                              </button>
                            ) : (
                              <span className="shrink-0 font-mono text-[11px] tabular-nums text-slate-500">
                                {formatTimestamp(seg.start_sec)} -{" "}
                                {formatTimestamp(seg.end_sec)}
                              </span>
                            )}
                            <span className="text-slate-800">{seg.text}</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  </div>
                )}

                {/* Retrieved Slang Entries */}
                <div>
                  <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Matched Knowledge Base Entries
                  </h3>
                  {result.matched_slang.length === 0 ? (
                    <p className="text-xs text-slate-500">
                      No slang knowledge base entries matched this item.
                    </p>
                  ) : (
                    <div className="overflow-x-auto rounded-md border border-slate-200">
                      <table className="min-w-full divide-y divide-slate-200 text-left text-xs">
                        <thead className="bg-slate-50 text-[11px] font-medium text-slate-600">
                          <tr>
                            <th className="px-3 py-2">Term</th>
                            <th className="px-3 py-2">Locale</th>
                            <th className="px-3 py-2">Match</th>
                            <th className="px-3 py-2">Default Risk</th>
                            <th className="px-3 py-2 text-right">Score</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 bg-white">
                          {result.matched_slang.map((entry) => (
                            <tr key={entry.id}>
                              <td className="px-3 py-2 font-mono font-medium text-slate-900">
                                {entry.term}
                              </td>
                              <td className="px-3 py-2 text-slate-600">
                                {entry.language}
                              </td>
                              <td className="px-3 py-2 font-mono text-[11px] text-slate-600">
                                {entry.match_source}
                              </td>
                              <td className="px-3 py-2">
                                <span
                                  className={`rounded border px-1.5 py-0.5 text-[11px] font-medium ${formatRiskBadge(
                                    entry.default_risk
                                  )}`}
                                >
                                  {entry.default_risk.replace(/_/g, " ")}
                                </span>
                              </td>
                              <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                                {entry.score.toFixed(2)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Baseline Comparison Strip */}
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                  Baseline Comparison
                </h3>
                {comparison && (
                  <span
                    className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${comparison.className}`}
                  >
                    {comparison.label}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-600">
                      Static Keyword Filter
                    </span>
                    <span
                      className={`rounded border px-1.5 py-0.5 font-mono text-[11px] font-medium ${
                        result.baseline.flagged
                          ? "border-rose-200 bg-rose-50 text-rose-800"
                          : "border-emerald-200 bg-emerald-50 text-emerald-800"
                      }`}
                    >
                      {result.baseline.verdict}
                    </span>
                  </div>
                  <div className="mt-2">
                    {result.baseline.matched_terms.length > 0 ? (
                      <div className="flex flex-wrap gap-1">
                        {result.baseline.matched_terms.map((term) => (
                          <span
                            key={term}
                            className="rounded border border-slate-300 bg-white px-1.5 py-0.5 font-mono text-[11px] text-slate-800"
                          >
                            {term}
                          </span>
                        ))}
                      </div>
                    ) : (
                      <p className="text-xs text-slate-500">
                        No static blocklist terms matched.
                      </p>
                    )}
                  </div>
                </div>

                <div className="rounded-md border border-slate-200 bg-slate-50 p-3">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-600">
                      VaaniGuard Context Judge
                    </span>
                    {verdictMeta && (
                      <span
                        className={`rounded border px-1.5 py-0.5 text-[11px] font-medium ${verdictMeta.className}`}
                      >
                        {verdictMeta.label}
                      </span>
                    )}
                  </div>
                  <p className="mt-2 text-xs text-slate-600">
                    {comparison?.detail}
                  </p>
                </div>
              </div>
            </div>

            {/* Collapsible API JSON Payload */}
            <div className="rounded-lg border border-slate-200 bg-white">
              <div className="flex items-center justify-between px-4 py-2.5">
                <button
                  type="button"
                  onClick={() => setJsonOpen((prev) => !prev)}
                  className="flex items-center gap-1.5 text-xs font-semibold text-slate-700 hover:text-slate-900"
                >
                  {jsonOpen ? (
                    <ChevronDown className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" />
                  )}
                  API JSON Response
                </button>
                <button
                  type="button"
                  onClick={handleCopyJson}
                  className="inline-flex items-center gap-1 rounded border border-slate-300 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                >
                  {copiedJson ? (
                    <>
                      <Check className="h-3 w-3 text-emerald-700" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="h-3 w-3" />
                      Copy JSON
                    </>
                  )}
                </button>
              </div>
              {jsonOpen && (
                <pre className="max-h-96 overflow-auto border-t border-slate-200 bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-800">
                  {JSON.stringify(result, null, 2)}
                </pre>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
