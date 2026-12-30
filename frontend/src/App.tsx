import { useCallback, useEffect, useState } from "react";
import { Shield, Inbox, BookOpen, BarChart3, Webhook } from "lucide-react";
import ApiWebhooks from "./components/ApiWebhooks";
import EscalationQueue from "./components/EscalationQueue";
import MetricsBenchmarks from "./components/MetricsBenchmarks";
import ModerationStudio from "./components/ModerationStudio";
import SlangBank from "./components/SlangBank";
import { fetchTriageQueue } from "./lib/api";

type TabId = "workbench" | "triage" | "slang" | "metrics" | "api";

const NAV_ITEMS: { id: TabId; label: string; icon: typeof Shield }[] = [
  { id: "workbench", label: "Moderation Studio", icon: Shield },
  { id: "triage", label: "Escalation Queue", icon: Inbox },
  { id: "slang", label: "Dialect & Slang Bank", icon: BookOpen },
  { id: "metrics", label: "Metrics & Benchmarks", icon: BarChart3 },
  { id: "api", label: "API & Webhooks", icon: Webhook },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("workbench");
  const [pendingCount, setPendingCount] = useState<number>(0);

  const refreshPendingCount = useCallback(async () => {
    try {
      const items = await fetchTriageQueue("pending", 100);
      setPendingCount(items.length);
    } catch {
      // Non-fatal if backend is unreachable on initial mount
    }
  }, []);

  useEffect(() => {
    refreshPendingCount();
  }, [refreshPendingCount]);

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#1E293B]">
      {/* Minimal Enterprise Header (no vanity telemetry) */}
      <header className="sticky top-0 z-20 border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-md bg-emerald-700 text-white">
              <Shield className="h-4 w-4" />
            </div>
            <div className="flex items-baseline gap-2.5">
              <h1 className="text-sm font-semibold tracking-tight text-slate-900">
                VaaniGuard
              </h1>
              <span className="text-xs text-slate-500">
                Trust & Safety Workbench
              </span>
            </div>
          </div>

          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-600">
            API v1
          </span>
        </div>

        {/* Clean Tab Bar */}
        <nav className="mx-auto flex max-w-7xl gap-6 overflow-x-auto px-6">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const isActive = activeTab === id;
            return (
              <button
                key={id}
                onClick={() => setActiveTab(id)}
                className={`flex shrink-0 items-center gap-2 border-b-2 pb-2.5 pt-1 text-xs font-medium transition-colors ${
                  isActive
                    ? "border-emerald-700 text-slate-900"
                    : "border-transparent text-slate-500 hover:text-slate-800"
                }`}
              >
                <Icon
                  className={`h-3.5 w-3.5 ${
                    isActive ? "text-emerald-700" : "text-slate-400"
                  }`}
                />
                <span>{label}</span>
                {id === "triage" && pendingCount > 0 && (
                  <span className="rounded border border-slate-300 bg-slate-100 px-1.5 py-0.2 font-mono text-[10px] tabular-nums text-slate-700">
                    {pendingCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Workspace */}
      <main className="mx-auto max-w-7xl px-6 py-5">
        {activeTab === "workbench" && (
          <ModerationStudio onQueueChanged={refreshPendingCount} />
        )}
        {activeTab === "triage" && (
          <EscalationQueue onQueueChanged={refreshPendingCount} />
        )}
        {activeTab === "slang" && <SlangBank />}
        {activeTab === "metrics" && <MetricsBenchmarks />}
        {activeTab === "api" && <ApiWebhooks />}
      </main>
    </div>
  );
}
