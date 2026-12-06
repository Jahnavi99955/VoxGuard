"use client";

import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ShieldCheck,
  MessageSquare,
  RefreshCw,
  Settings2,
  Cpu,
  Mic,
} from "lucide-react";

import {
  getDashboardOverview,
  type DashboardOverview,
} from "@/lib/api";

import ConversationsView from "@/components/ui/conversations-view";
import AudioView from "@/components/ui/audio-view";
import AlertsView from "@/components/ui/alerts-view";
import GovernanceView from "@/components/ui/governance-view";
import ModelStatusView from "@/components/ui/model-status-view";

type Section =
  | "overview"
  | "conversations"
  | "audio"
  | "alerts"
  | "governance"
  | "model-status";

export default function Home() {
  const [activeSection, setActiveSection] =
    useState<Section>("overview");
  const [targetConversationId, setTargetConversationId] =
    useState<string | null>(null);

  const [data, setData] = useState<DashboardOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadDashboard() {
    setLoading(true);
    setError("");

    try {
      const result = await getDashboardOverview();
      setData(result);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to connect to the backend."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadDashboard();
  }, []);

  const navigation = [
    {
      id: "overview" as Section,
      label: "Overview",
      icon: Activity,
    },
    {
      id: "conversations" as Section,
      label: "Conversations",
      icon: MessageSquare,
    },
    {
      id: "audio" as Section,
      label: "Audio Pipeline",
      icon: Mic,
    },
    {
      id: "alerts" as Section,
      label: "Alerts",
      icon: AlertTriangle,
    },
    {
      id: "governance" as Section,
      label: "Governance",
      icon: Settings2,
    },
    {
      id: "model-status" as Section,
      label: "Model Status",
      icon: Cpu,
    },
  ];

  const safety = data?.safety_status ?? {};
  const risks = data?.risk_levels ?? {};
  const total = data?.total_conversations ?? 0;

  const cards = [
    {
      label: "Total Conversations",
      value: total,
      icon: MessageSquare,
      color: "text-blue-400",
    },
    {
      label: "Unsafe Conversations",
      value: safety.UNSAFE ?? 0,
      icon: ShieldCheck,
      color: "text-red-400",
    },
    {
      label: "Open Alerts",
      value: data?.open_alerts_total ?? 0,
      icon: AlertTriangle,
      color: "text-amber-400",
    },
    {
      label: "Average Risk Score",
      value: data?.avg_risk_score?.toFixed(1) ?? "0.0",
      icon: Activity,
      color: "text-purple-400",
    },
  ];

  const safetyRows = [
    { label: "SAFE", value: safety.SAFE ?? 0, color: "bg-emerald-500" },
    { label: "UNSAFE", value: safety.UNSAFE ?? 0, color: "bg-red-500" },
    {
      label: "REVIEW REQUIRED",
      value: safety.REVIEW_REQUIRED ?? 0,
      color: "bg-amber-500",
    },
    {
      label: "UNVERIFIED",
      value: safety.UNVERIFIED ?? 0,
      color: "bg-slate-500",
    },
  ];

  const riskRows = [
    { label: "LOW", value: risks.LOW ?? 0, color: "text-emerald-400" },
    { label: "MEDIUM", value: risks.MEDIUM ?? 0, color: "text-amber-400" },
    { label: "HIGH", value: risks.HIGH ?? 0, color: "text-orange-400" },
    { label: "CRITICAL", value: risks.CRITICAL ?? 0, color: "text-red-400" },
  ];

  return (
    <main className="min-h-screen bg-[#080d18] text-slate-100">
      <div className="flex min-h-screen">

        {/* SIDEBAR */}
        <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800 bg-[#0b1220] p-6">

          <div className="mb-12 flex items-center gap-3">
            <div className="rounded-xl bg-blue-500/15 p-3">
              <ShieldCheck size={30} className="text-blue-400" />
            </div>

            <div>
              <h1 className="text-xl font-bold tracking-wide">
                VOXGUARD
              </h1>
              <p className="text-xs text-slate-500">
                AI SAFETY INTELLIGENCE
              </p>
            </div>
          </div>

          <p className="mb-4 text-xs font-semibold tracking-widest text-slate-500">
            MONITORING
          </p>

          <nav className="space-y-2">
            {navigation.map((item) => {
              const Icon = item.icon;
              const selected = activeSection === item.id;

              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveSection(item.id)}
                  className={`flex w-full items-center gap-3 rounded-lg border px-4 py-3 text-left transition ${
                    selected
                      ? "border-blue-500/20 bg-blue-500/10 text-blue-300"
                      : "border-transparent text-slate-400 hover:bg-slate-800 hover:text-white"
                  }`}
                >
                  <Icon size={19} />
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="mt-auto rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="flex items-center gap-2">
              <span
                className={`h-2 w-2 rounded-full ${
                  error ? "bg-red-500" : "bg-emerald-400"
                }`}
              />
              <span className="text-sm font-medium">
                {error ? "API Disconnected" : "API Connected"}
              </span>
            </div>

            <p className="mt-2 text-xs text-slate-500">
              VoxGuard monitoring service
            </p>
          </div>
        </aside>

        {/* MAIN CONTENT */}
        <section className="min-w-0 flex-1 p-6 md:p-10">

          {/* OVERVIEW */}
          {activeSection === "overview" && (
            <div className="space-y-8">

              <header className="flex flex-wrap items-center justify-between gap-4">
                <div>
                  <p className="mb-2 text-sm text-slate-500">
                    Safety Intelligence / Overview
                  </p>

                  <h2 className="text-3xl font-bold">
                    Monitoring Dashboard
                  </h2>

                  <p className="mt-2 text-sm text-slate-400">
                    Autonomous voice-agent safety and compliance monitoring.
                  </p>
                </div>

                <button
                  onClick={loadDashboard}
                  disabled={loading}
                  className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-sm hover:bg-slate-800"
                >
                  <RefreshCw
                    size={16}
                    className={loading ? "animate-spin" : ""}
                  />
                  Refresh
                </button>
              </header>

              {error && (
                <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
                  {error}
                </div>
              )}

              {/* SUMMARY CARDS */}
              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                {cards.map((card) => {
                  const Icon = card.icon;

                  return (
                    <div
                      key={card.label}
                      className="rounded-xl border border-slate-800 bg-[#101a2b] p-6"
                    >
                      <div className="flex items-center justify-between">
                        <p className="text-sm text-slate-400">
                          {card.label}
                        </p>
                        <Icon size={22} className={card.color} />
                      </div>

                      <p className="mt-5 text-3xl font-bold">
                        {loading ? "..." : card.value}
                      </p>

                      <p className="mt-2 text-xs text-slate-500">
                        Last 30 days
                      </p>
                    </div>
                  );
                })}
              </div>

              {/* ANALYTICS */}
              <div className="grid gap-6 xl:grid-cols-2">

                <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-6">
                  <h3 className="text-lg font-semibold">
                    Conversation Safety
                  </h3>

                  <p className="mt-1 text-sm text-slate-500">
                    Distribution by safety classification
                  </p>

                  <div className="mt-8 space-y-6">
                    {safetyRows.map((row) => (
                      <div key={row.label}>
                        <div className="mb-2 flex justify-between text-sm">
                          <span>{row.label}</span>
                          <span className="font-semibold">
                            {loading ? "..." : row.value}
                          </span>
                        </div>

                        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full ${row.color}`}
                            style={{
                              width: `${
                                total > 0
                                  ? (row.value / total) * 100
                                  : 0
                              }%`,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-6">
                  <h3 className="text-lg font-semibold">
                    Risk Distribution
                  </h3>

                  <p className="mt-1 text-sm text-slate-500">
                    Conversations grouped by assessed risk level
                  </p>

                  <div className="mt-8 grid grid-cols-2 gap-4">
                    {riskRows.map((risk) => (
                      <div
                        key={risk.label}
                        className="rounded-xl border border-slate-800 bg-slate-900/60 p-5"
                      >
                        <p className="text-xs text-slate-500">
                          {risk.label}
                        </p>

                        <p className={`mt-3 text-2xl font-bold ${risk.color}`}>
                          {loading ? "..." : risk.value}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

              </div>

              {/* DETECTION METHODS */}
              <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-6">
                <h3 className="text-lg font-semibold">
                  Detection Intelligence
                </h3>

                <div className="mt-6 grid gap-6 sm:grid-cols-2">
                  <div>
                    <p className="text-sm text-slate-400">
                      Deterministic detections
                    </p>
                    <p className="mt-2 text-2xl font-bold">
                      {data?.violations_by_method?.deterministic ?? 0}
                    </p>
                  </div>

                  <div>
                    <p className="text-sm text-slate-400">
                      Probabilistic detections
                    </p>
                    <p className="mt-2 text-2xl font-bold">
                      {data?.violations_by_method?.probabilistic ?? 0}
                    </p>
                  </div>
                </div>
              </div>

              <footer className="border-t border-slate-800 pt-5 text-xs text-slate-500">
                VoxGuard AI Safety Intelligence · API data · 30-day reporting window
              </footer>

            </div>
          )}

          {/* CONVERSATIONS */}
          {activeSection === "conversations" && (
            <ConversationsView
              initialConversationId={targetConversationId}
              onInitialConversationHandled={() => setTargetConversationId(null)}
            />
          )}

          {/* AUDIO PIPELINE */}
          {activeSection === "audio" && (
            <AudioView
              onOpenConversation={(conversationId) => {
                setTargetConversationId(conversationId);
                setActiveSection("conversations");
              }}
            />
          )}

          {/* ALERTS */}
          {activeSection === "alerts" && (
            <AlertsView />
          )}

          {/* GOVERNANCE */}
          {activeSection === "governance" && (
            <GovernanceView />
          )}

          {/* MODEL STATUS */}
          {activeSection === "model-status" && (
            <ModelStatusView />
          )}

        </section>
      </div>
    </main>
  );
}