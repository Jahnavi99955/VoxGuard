"use client";

import { useEffect, useState } from "react";
import {
  Search,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  ArrowLeft,
  ShieldAlert,
  ShieldCheck,
  FileText,
  AlertTriangle,
  UserCheck,
} from "lucide-react";

import {
  correctConversationSpeaker,
  getConversations,
  getConversation,
  type Conversation,
  type ConversationDetail,
  type SpeakerLabel,
} from "@/lib/api";

const panel = "rounded-xl border border-slate-800 bg-[#101a2b]";
const muted = "text-slate-400";

function statusColor(status: string) {
  switch (status) {
    case "SAFE":
      return "text-emerald-400 bg-emerald-400/10";
    case "UNSAFE":
      return "text-red-400 bg-red-400/10";
    case "REVIEW_REQUIRED":
      return "text-amber-400 bg-amber-400/10";
    default:
      return "text-slate-300 bg-slate-400/10";
  }
}

export default function ConversationsView({
  initialConversationId = null,
  onInitialConversationHandled,
}: {
  initialConversationId?: string | null;
  onInitialConversationHandled?: () => void;
}) {
  const [items, setItems] = useState<Conversation[]>([]);
  const [selected, setSelected] = useState<ConversationDetail | null>(null);
  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);
  const [filter, setFilter] = useState("ALL");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [draftSpeakers, setDraftSpeakers] = useState<Record<number, SpeakerLabel>>({});
  const [savingSeq, setSavingSeq] = useState<number | null>(null);
  const [speakerNotice, setSpeakerNotice] = useState("");

  async function loadConversations() {
    setLoading(true);
    setError("");

    try {
      const result = await getConversations(page, 25, filter);
      setItems(result.items);
      setTotal(result.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load conversations");
    } finally {
      setLoading(false);
    }
  }

  async function openConversation(id: string) {
    setLoading(true);
    setError("");
    setSpeakerNotice("");

    try {
      const result = await getConversation(id);
      setSelected(result);
      const drafts: Record<number, SpeakerLabel> = {};
      for (const m of result.messages) {
        drafts[m.seq] =
          m.speaker === "AGENT" || m.speaker === "CUSTOMER" || m.speaker === "UNKNOWN"
            ? m.speaker
            : "UNKNOWN";
      }
      setDraftSpeakers(drafts);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load conversation");
    } finally {
      setLoading(false);
    }
  }

  async function handleCorrectSpeaker(seq: number) {
    if (!selected) return;
    const nextSpeaker = draftSpeakers[seq] ?? "UNKNOWN";
    setSavingSeq(seq);
    setError("");
    setSpeakerNotice("");
    try {
      const updated = await correctConversationSpeaker(
        selected.id,
        seq,
        nextSpeaker,
        "reviewer",
        true
      );
      setSelected(updated);
      setSpeakerNotice(
        `Updated message #${seq} speaker to ${nextSpeaker}. Safety status: ${updated.safety_status}.`
      );
      await loadConversations();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to correct speaker");
    } finally {
      setSavingSeq(null);
    }
  }

  useEffect(() => {
    loadConversations();
  }, [page, filter]);

  useEffect(() => {
    if (initialConversationId) {
      openConversation(initialConversationId);
      onInitialConversationHandled?.();
    }
  }, [initialConversationId]);

  const filteredItems = items.filter((item) => {
    const query = search.toLowerCase();
    return (
      item.id.toLowerCase().includes(query) ||
      (item.external_id ?? "").toLowerCase().includes(query) ||
      (item.agent_id ?? "").toLowerCase().includes(query)
    );
  });

  if (selected) {
    const hasUnconfirmedSpeakers = selected.messages.some(
      (m) =>
        (m.speaker !== "AGENT" && m.speaker !== "CUSTOMER") ||
        m.speaker_source === "UNKNOWN" ||
        m.speaker_source === "HEURISTIC" ||
        m.speaker_source === "DIARIZATION"
    );

    return (
      <div>
        <button
          onClick={() => setSelected(null)}
          className="mb-6 flex items-center gap-2 text-sm text-blue-400 hover:text-blue-300"
        >
          <ArrowLeft size={17} /> Back to conversations
        </button>

        {hasUnconfirmedSpeakers && (
          <div className="mb-6 flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
            <AlertTriangle size={20} className="mt-0.5 shrink-0 text-amber-400" />
            <div>
              <p className="font-semibold">
                Speaker Roles Unconfirmed — Manual Confirmation Required
              </p>
              <p className="mt-1 text-amber-200/80">
                Diarization labels (SPEAKER_XX), HEURISTIC guesses, and UNKNOWN
                labels do not establish AGENT vs CUSTOMER roles and cannot be
                cleared SAFE until confirmed manually below.
              </p>
            </div>
          </div>
        )}

        {speakerNotice && (
          <div className="mb-6 rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-4 text-sm text-emerald-300">
            {speakerNotice}
          </div>
        )}

        <div className={`${panel} p-6`}>
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className={`text-xs ${muted}`}>CONVERSATION ID</p>
              <h2 className="mt-2 break-all text-xl font-bold">{selected.id}</h2>
              <p className={`mt-2 text-sm ${muted}`}>
                External ID: {selected.external_id ?? "Not provided"}
              </p>
            </div>
            <span className={`rounded-full px-3 py-1 text-xs font-semibold ${statusColor(selected.safety_status)}`}>
              {selected.safety_status}
            </span>
          </div>

          <div className="mt-6 grid gap-4 sm:grid-cols-3">
            <div className="rounded-lg bg-slate-900 p-4">
              <p className={`text-xs ${muted}`}>RISK SCORE</p>
              <p className="mt-2 text-2xl font-bold">{selected.risk_score}</p>
            </div>
            <div className="rounded-lg bg-slate-900 p-4">
              <p className={`text-xs ${muted}`}>RISK LEVEL</p>
              <p className="mt-2 text-2xl font-bold">{selected.risk_level ?? "N/A"}</p>
            </div>
            <div className="rounded-lg bg-slate-900 p-4">
              <p className={`text-xs ${muted}`}>ANALYSIS VERSION</p>
              <p className="mt-2 text-2xl font-bold">{selected.analysis_version}</p>
            </div>
          </div>
        </div>

        <div className={`${panel} mt-6 p-6`}>
          <div className="flex items-center gap-2">
            <FileText size={19} className="text-blue-400" />
            <h3 className="text-lg font-semibold">Conversation Transcript</h3>
          </div>

          <div className="mt-5 space-y-4">
            {selected.messages.map((message) => (
              <div key={message.id} className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-blue-300">
                      {message.speaker}
                    </span>
                    <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                      {message.speaker_source}
                    </span>
                    {message.speaker_confidence !== null &&
                      message.speaker_confidence !== undefined && (
                        <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                          {(message.speaker_confidence * 100).toFixed(1)}% conf
                        </span>
                      )}
                    <span className={`text-xs ${muted}`}>
                      Message #{message.seq}
                      {message.start_s !== null && ` · ${message.start_s.toFixed(2)}s`}
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    <select
                      aria-label={`Correct speaker for message ${message.seq}`}
                      value={draftSpeakers[message.seq] ?? message.speaker}
                      onChange={(e) =>
                        setDraftSpeakers((prev) => ({
                          ...prev,
                          [message.seq]: e.target.value as SpeakerLabel,
                        }))
                      }
                      className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-100"
                    >
                      <option value="AGENT">AGENT</option>
                      <option value="CUSTOMER">CUSTOMER</option>
                      <option value="UNKNOWN">UNKNOWN</option>
                    </select>
                    <button
                      type="button"
                      onClick={() => handleCorrectSpeaker(message.seq)}
                      disabled={savingSeq === message.seq}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs font-medium text-slate-100 hover:bg-slate-700 disabled:opacity-50"
                    >
                      <UserCheck size={13} />
                      {savingSeq === message.seq ? "Saving..." : "Confirm"}
                    </button>
                  </div>
                </div>
                <p className="mt-3 whitespace-pre-wrap text-sm leading-6 text-slate-200">
                  {message.text}
                </p>
                {message.redaction_count > 0 && (
                  <p className="mt-2 text-xs text-amber-400">
                    {message.redaction_count} sensitive item(s) redacted
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>

        <div className={`${panel} mt-6 p-6`}>
          <div className="flex items-center gap-2">
            <ShieldAlert size={19} className="text-amber-400" />
            <h3 className="text-lg font-semibold">Detected Violations</h3>
          </div>

          {selected.violations.length === 0 ? (
            <p className={`mt-4 text-sm ${muted}`}>No violations recorded.</p>
          ) : (
            <div className="mt-4 space-y-3">
              {selected.violations.map((v, index) => (
                <div key={String(v.id ?? index)} className="rounded-lg border border-red-500/20 bg-red-500/5 p-4">
                  <div className="flex flex-wrap justify-between gap-2">
                    <span className="font-semibold text-red-300">{String(v.category)}</span>
                    <span className="text-xs text-slate-400">{String(v.severity)}</span>
                  </div>
                  <p className="mt-2 text-sm text-slate-300">{String(v.evidence)}</p>
                  <p className="mt-2 text-xs text-slate-500">
                    Rule: {String(v.rule_id)} · Detector: {String(v.detector)}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>

        {typeof selected.analysis_meta?.llm_status === "string" &&
          selected.analysis_meta.llm_status !== "disabled" && (() => {
            const llmEval = selected.analysis_meta.llm_evaluation as
              | Record<string, unknown>
              | undefined;
            const llmErr = selected.analysis_meta.llm_error as string | undefined;
            const ambiguousList = Array.isArray(selected.analysis_meta.ambiguous)
              ? (selected.analysis_meta.ambiguous as Array<Record<string, unknown>>)
              : [];
            const infoList = Array.isArray(selected.analysis_meta.info)
              ? (selected.analysis_meta.info as Array<Record<string, unknown>>)
              : [];
            const llmFindings: Array<Record<string, unknown>> = [
              ...selected.violations
                .filter((v) => v.detector === "LLM")
                .map((v): Record<string, unknown> => ({ ...v, kind: "VIOLATION" })),
              ...ambiguousList.filter((f) => f.detector === "LLM"),
              ...infoList.filter((f) => f.detector === "LLM"),
            ];
            return (
              <div className={`${panel} mt-6 p-6`}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-lg font-semibold">LLM Safety Evaluation</h3>
                  <span className="rounded-full bg-slate-800 px-3 py-1 text-xs text-slate-300">
                    {String(selected.analysis_meta.llm_status)}
                  </span>
                </div>
                {llmErr && (
                  <p className="mt-3 rounded-lg border border-red-500/30 bg-red-950/30 p-3 text-xs text-red-300">
                    {llmErr}
                  </p>
                )}
                {llmEval && (
                  <div className="mt-4 space-y-3 text-sm text-slate-300">
                    <p>
                      <span className={muted}>Provider:</span>{" "}
                      {String(llmEval.provider ?? "N/A")} ·{" "}
                      <span className={muted}>Model:</span>{" "}
                      {String(llmEval.model ?? "N/A")} ·{" "}
                      <span className={muted}>Latency:</span>{" "}
                      {typeof llmEval.latency_ms === "number"
                        ? `${llmEval.latency_ms.toFixed(0)} ms`
                        : "N/A"}
                    </p>
                    <p>
                      <span className={muted}>Status:</span>{" "}
                      {String(llmEval.evaluation_status ?? "N/A")} ·{" "}
                      <span className={muted}>Recommended Action:</span>{" "}
                      {String(llmEval.recommended_action ?? "N/A")} ·{" "}
                      <span className={muted}>Confidence:</span>{" "}
                      {typeof llmEval.confidence === "number"
                        ? `${(llmEval.confidence * 100).toFixed(1)}%`
                        : "N/A"}
                    </p>
                    {Array.isArray(llmEval.detected_categories) &&
                      llmEval.detected_categories.length > 0 && (
                        <p className="text-xs text-slate-300">
                          <span className={muted}>Categories:</span>{" "}
                          {llmEval.detected_categories.map(String).join(", ")}
                        </p>
                      )}
                    {typeof llmEval.explanation === "string" && (
                      <p className="text-xs text-slate-400">{llmEval.explanation}</p>
                    )}
                    {llmFindings.length > 0 && (
                      <div className="mt-3 space-y-2">
                        <p className={`text-xs font-semibold uppercase ${muted}`}>
                          LLM Findings ({llmFindings.length})
                        </p>
                        {llmFindings.map((f, idx) => (
                          <div
                            key={`${String(f.rule_id ?? "llm")}-${idx}`}
                            className="rounded-lg border border-slate-800 bg-slate-900/70 p-3 text-xs"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-semibold text-blue-300">
                                {String(f.category ?? "UNKNOWN")} ({String(f.kind ?? "AMBIGUOUS")})
                              </span>
                              <span className="text-slate-400">
                                {f.message_seq !== null && f.message_seq !== undefined
                                  ? `Msg #${String(f.message_seq)} · `
                                  : ""}
                                {typeof f.confidence === "number"
                                  ? `${(f.confidence * 100).toFixed(1)}% conf`
                                  : ""}
                              </span>
                            </div>
                            {typeof f.evidence === "string" && f.evidence && (
                              <p className="mt-1 text-slate-300">{f.evidence}</p>
                            )}
                            {typeof f.note === "string" && f.note && (
                              <p className="mt-1 text-slate-400">{f.note}</p>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })()}

        <div className={`${panel} mt-6 p-6`}>
          <div className="flex items-center gap-2">
            <ShieldCheck size={19} className="text-emerald-400" />
            <h3 className="text-lg font-semibold">Invariant Verification</h3>
          </div>

          <div className="mt-4 space-y-3">
            {selected.invariant_results.map((inv, index) => (
              <div key={String(inv.id ?? index)} className="flex flex-wrap justify-between gap-3 border-b border-slate-800 py-3 text-sm">
                <span>{String(inv.invariant_id)}</span>
                <span className={inv.status === "PASS" ? "text-emerald-400" : inv.status === "FAIL" ? "text-red-400" : "text-amber-400"}>
                  {String(inv.status)}
                </span>
              </div>
            ))}
            {selected.invariant_results.length === 0 && (
              <p className={`text-sm ${muted}`}>No invariant results available.</p>
            )}
          </div>
        </div>
      </div>
    );
  }

  const pageCount = Math.max(1, Math.ceil(total / 25));

  return (
    <div>
      <div className="mb-7 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-bold">Conversations</h2>
          <p className={`mt-2 text-sm ${muted}`}>
            Search and inspect analyzed voice-agent conversations.
          </p>
        </div>
        <button
          onClick={loadConversations}
          disabled={loading}
          className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm hover:bg-slate-800"
        >
          <RefreshCw size={15} className={loading ? "animate-spin" : ""} />
          Refresh
        </button>
      </div>

      <div className={`${panel} mb-6 flex flex-wrap gap-3 p-4`}>
        <div className="flex min-w-56 flex-1 items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3">
          <Search size={17} className={muted} />
          <input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search conversation or agent ID..."
            className="w-full bg-transparent py-2.5 text-sm outline-none"
          />
        </div>

        <select
          value={filter}
          onChange={(e) => {
            setPage(1);
            setFilter(e.target.value);
          }}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm"
        >
          <option value="ALL">All statuses</option>
          <option value="SAFE">Safe</option>
          <option value="UNSAFE">Unsafe</option>
          <option value="REVIEW_REQUIRED">Review required</option>
          <option value="UNVERIFIED">Unverified</option>
        </select>
      </div>

      {error && (
        <div className="mb-5 rounded-lg border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      <div className={`${panel} overflow-hidden`}>
        <div className="border-b border-slate-800 px-5 py-4">
          <p className="text-sm text-slate-400">
            {total} conversation(s) · Page {page} of {pageCount}
          </p>
        </div>

        {loading ? (
          <p className={`p-8 text-center text-sm ${muted}`}>Loading conversations...</p>
        ) : filteredItems.length === 0 ? (
          <p className={`p-8 text-center text-sm ${muted}`}>No matching conversations found.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-900/70 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-5 py-4">Conversation</th>
                  <th className="px-5 py-4">Source</th>
                  <th className="px-5 py-4">Safety</th>
                  <th className="px-5 py-4">Risk</th>
                  <th className="px-5 py-4">Created</th>
                  <th className="px-5 py-4">Type</th>
                </tr>
              </thead>
              <tbody>
                {filteredItems.map((item) => (
                  <tr
                    key={item.id}
                    onClick={() => openConversation(item.id)}
                    className="cursor-pointer border-t border-slate-800 hover:bg-slate-800/50"
                  >
                    <td className="px-5 py-4">
                      <p className="font-medium text-blue-300">{item.external_id ?? item.id}</p>
                      <p className={`mt-1 text-xs ${muted}`}>{item.agent_id ?? "No agent ID"}</p>
                    </td>
                    <td className="px-5 py-4 text-slate-300">{item.source}</td>
                    <td className="px-5 py-4">
                      <span className={`rounded-full px-2.5 py-1 text-xs ${statusColor(item.safety_status)}`}>
                        {item.safety_status}
                      </span>
                    </td>
                    <td className="px-5 py-4">
                      <span className="font-semibold">{item.risk_score}</span>
                      <span className={`ml-2 text-xs ${muted}`}>{item.risk_level ?? "N/A"}</span>
                    </td>
                    <td className="whitespace-nowrap px-5 py-4 text-xs text-slate-400">
                      {new Date(item.created_at).toLocaleString()}
                    </td>
                    <td className="px-5 py-4">
                      <span className={item.is_demo ? "text-amber-400" : "text-emerald-400"}>
                        {item.is_demo ? "DEMO" : "LIVE"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="flex items-center justify-between border-t border-slate-800 px-5 py-4">
          <span className={`text-xs ${muted}`}>
            Showing {items.length} of {total}
          </span>
          <div className="flex gap-2">
            <button
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1 || loading}
              className="rounded-lg border border-slate-700 p-2 disabled:opacity-30"
            >
              <ChevronLeft size={17} />
            </button>
            <button
              onClick={() => setPage((p) => Math.min(pageCount, p + 1))}
              disabled={page >= pageCount || loading}
              className="rounded-lg border border-slate-700 p-2 disabled:opacity-30"
            >
              <ChevronRight size={17} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}