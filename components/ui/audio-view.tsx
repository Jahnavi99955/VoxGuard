"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  ExternalLink,
  FileAudio,
  Info,
  Mic,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Upload,
  UserCheck,
  X,
  XCircle,
} from "lucide-react";

import {
  correctConversationSpeaker,
  getAudioRecording,
  getAudioRecordings,
  getAudioStatus,
  getConversation,
  retryAudioTranscription,
  uploadAudioFile,
  type AudioPipelineStatus,
  type AudioRecording,
  type ConversationDetail,
  type SpeakerLabel,
  type SpeakerStrategy,
} from "@/lib/api";

const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;
const ALLOWED_EXTENSIONS = [".wav", ".mp3"];

const panel = "rounded-xl border border-slate-800 bg-[#101a2b]";
const muted = "text-slate-400";

const STRATEGY_OPTIONS: Array<{
  value: SpeakerStrategy;
  label: string;
  hint: string;
}> = [
  {
    value: "DIARIZATION",
    label: "DIARIZATION (Automatic voice clustering — recommended)",
    hint: "Detects distinct speakers locally (SPEAKER_00, SPEAKER_01...). Roles still require manual AGENT/CUSTOMER confirmation.",
  },
  {
    value: "UNKNOWN",
    label: "UNKNOWN (No speaker guess)",
    hint: "Marks every segment UNKNOWN until a human reviewer assigns speakers.",
  },
  {
    value: "ALTERNATING_AGENT_FIRST",
    label: "ALTERNATING_AGENT_FIRST (Heuristic)",
    hint: "Alternates AGENT / CUSTOMER starting with AGENT. Marked HEURISTIC; requires manual confirmation.",
  },
  {
    value: "ALTERNATING_CUSTOMER_FIRST",
    label: "ALTERNATING_CUSTOMER_FIRST (Heuristic)",
    hint: "Alternates CUSTOMER / AGENT starting with CUSTOMER. Marked HEURISTIC; requires manual confirmation.",
  },
];

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDuration(seconds: number | null): string {
  if (seconds === null || seconds === undefined) return "—";
  return `${seconds.toFixed(2)}s`;
}

function formatTimestamp(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined) return "—";
  return `${seconds.toFixed(2)}s`;
}

function statusBadge(status: string): string {
  switch (status.toUpperCase()) {
    case "TRANSCRIBED":
    case "COMPLETED":
    case "SAFE":
      return "bg-emerald-500/15 text-emerald-400 border-emerald-500/30";
    case "FAILED":
      return "bg-red-500/15 text-red-400 border-red-500/30";
    case "PROCESSING":
    case "RUNNING":
    case "UPLOADED":
    case "REVIEW_REQUIRED":
      return "bg-amber-500/15 text-amber-400 border-amber-500/30";
    default:
      return "bg-slate-500/15 text-slate-300 border-slate-500/30";
  }
}

function speakerBadge(source: string): string {
  switch (source.toUpperCase()) {
    case "MANUAL":
    case "PROVIDED":
      return "bg-emerald-500/15 text-emerald-300";
    case "DIARIZATION":
      return "bg-blue-500/15 text-blue-300";
    case "HEURISTIC":
      return "bg-amber-500/15 text-amber-300";
    default:
      return "bg-slate-700/80 text-slate-300";
  }
}

function formatConfidence(value: number | null | undefined): string | null {
  if (value === null || value === undefined || Number.isNaN(value)) return null;
  return `${(value * 100).toFixed(1)}%`;
}

function validateClientFile(file: File): string | null {
  const name = file.name.toLowerCase();
  const hasAllowedExt = ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext));
  if (!hasAllowedExt) {
    return "Unsupported file format. Only .wav and .mp3 files are accepted.";
  }
  if (file.size <= 0) {
    return "Selected audio file is empty (0 bytes).";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return `File size (${formatBytes(file.size)}) exceeds the 50 MB upload limit.`;
  }
  return null;
}

function detectedFormat(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith(".mp3")) return "MP3";
  if (lower.endsWith(".wav")) return "WAV";
  return "UNKNOWN";
}

export default function AudioView({
  onOpenConversation,
}: {
  onOpenConversation?: (conversationId: string) => void;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pollTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [pipelineStatus, setPipelineStatus] =
    useState<AudioPipelineStatus | null>(null);
  const [recordings, setRecordings] = useState<AudioRecording[]>([]);
  const [selected, setSelected] = useState<AudioRecording | null>(null);
  const [linkedConv, setLinkedConv] = useState<ConversationDetail | null>(null);

  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);
  const [statusFilter, setStatusFilter] = useState("ALL");
  const pageSize = 15;

  const [loadingList, setLoadingList] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [speakerStrategy, setSpeakerStrategy] =
    useState<SpeakerStrategy>("DIARIZATION");
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadError, setUploadError] = useState("");
  const [retrying, setRetrying] = useState(false);

  // Speaker correction state
  const [reviewer, setReviewer] = useState("reviewer");
  const [draftSpeakers, setDraftSpeakers] = useState<Record<number, SpeakerLabel>>({});
  const [savingSeq, setSavingSeq] = useState<number | null>(null);
  const [speakerMessage, setSpeakerMessage] = useState("");

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const loadPipelineStatus = useCallback(async () => {
    try {
      const status = await getAudioStatus();
      setPipelineStatus(status);
    } catch {
      // Handled via list fetch error banner if backend is unreachable
    }
  }, []);

  const loadRecordings = useCallback(async () => {
    setLoadingList(true);
    setError("");
    try {
      const res = await getAudioRecordings(page, pageSize, statusFilter);
      setRecordings(res.items);
      setTotal(res.total);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load audio recordings."
      );
    } finally {
      setLoadingList(false);
    }
  }, [page, statusFilter]);

  const loadLinkedConversation = useCallback(async (conversationId: string | null) => {
    if (!conversationId) {
      setLinkedConv(null);
      setDraftSpeakers({});
      return;
    }
    try {
      const conv = await getConversation(conversationId);
      setLinkedConv(conv);
      const nextDrafts: Record<number, SpeakerLabel> = {};
      for (const m of conv.messages) {
        const normalized =
          m.speaker === "AGENT" || m.speaker === "CUSTOMER" || m.speaker === "UNKNOWN"
            ? m.speaker
            : "UNKNOWN";
        nextDrafts[m.seq] = normalized;
      }
      setDraftSpeakers(nextDrafts);
    } catch {
      setLinkedConv(null);
    }
  }, []);

  const openRecording = useCallback(
    async (audioId: string, silent = false) => {
      if (!silent) {
        setLoadingDetail(true);
        setSpeakerMessage("");
        setError("");
      }
      try {
        const rec = await getAudioRecording(audioId);
        setSelected(rec);
        await loadLinkedConversation(rec.conversation_id);
        return rec;
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load audio recording details."
        );
        return null;
      } finally {
        if (!silent) {
          setLoadingDetail(false);
        }
      }
    },
    [loadLinkedConversation]
  );

  const pollUntilComplete = useCallback(
    (audioId: string) => {
      stopPolling();
      const tick = async () => {
        const rec = await openRecording(audioId, true);
        if (!rec) return;
        if (rec.status === "UPLOADED" || rec.status === "PROCESSING") {
          pollTimerRef.current = setTimeout(tick, 1200);
        } else {
          await loadRecordings();
          if (rec.status === "TRANSCRIBED") {
            setNotice(`Transcription completed for ${rec.filename}.`);
          } else if (rec.status === "FAILED") {
            setNotice("");
          }
        }
      };
      pollTimerRef.current = setTimeout(tick, 800);
    },
    [loadRecordings, openRecording, stopPolling]
  );

  useEffect(() => {
    loadPipelineStatus();
  }, [loadPipelineStatus]);

  useEffect(() => {
    loadRecordings();
  }, [loadRecordings]);

  useEffect(() => {
    return () => stopPolling();
  }, [stopPolling]);

  function handleChosenFile(file: File | null) {
    setUploadError("");
    setNotice("");
    if (!file) {
      setSelectedFile(null);
      return;
    }
    const validationError = validateClientFile(file);
    if (validationError) {
      setSelectedFile(null);
      setUploadError(validationError);
      return;
    }
    setSelectedFile(file);
  }

  async function handleUpload() {
    if (!selectedFile) {
      setUploadError("Please select a .wav or .mp3 file first.");
      return;
    }
    const validationError = validateClientFile(selectedFile);
    if (validationError) {
      setUploadError(validationError);
      return;
    }

    setUploading(true);
    setUploadProgress(0);
    setUploadError("");
    setNotice("");

    const startedAt = Date.now();
    const knownIds = new Set(recordings.map((r) => r.id));

    try {
      const rec = await uploadAudioFile(selectedFile, speakerStrategy, (pct) =>
        setUploadProgress(pct)
      );
      const isDuplicate =
        knownIds.has(rec.id) ||
        Date.parse(rec.created_at) < startedAt - 5000;

      setSelectedFile(null);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }

      if (isDuplicate) {
        setNotice(
          `Duplicate audio detected (matching SHA-256). Opened existing recording ${rec.id} without overwriting.`
        );
      } else {
        setNotice(
          `Audio uploaded (${rec.id}). Status: ${rec.status}.`
        );
      }

      await loadRecordings();
      await openRecording(rec.id);

      if (rec.status === "UPLOADED" || rec.status === "PROCESSING") {
        pollUntilComplete(rec.id);
      }
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : "Audio upload failed."
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleRetry(audioId: string) {
    setRetrying(true);
    setError("");
    setNotice("");
    try {
      const updated = await retryAudioTranscription(audioId, false);
      setSelected(updated);
      setNotice(`Retry queued for ${updated.filename}. Processing...`);
      await loadRecordings();
      pollUntilComplete(audioId);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Retry transcription failed."
      );
    } finally {
      setRetrying(false);
    }
  }

  async function handleSpeakerUpdate(seq: number) {
    if (!linkedConv) return;
    const nextSpeaker = draftSpeakers[seq] ?? "UNKNOWN";
    setSavingSeq(seq);
    setSpeakerMessage("");
    setError("");
    try {
      const updatedConv = await correctConversationSpeaker(
        linkedConv.id,
        seq,
        nextSpeaker,
        reviewer.trim() || "reviewer",
        true
      );
      setLinkedConv(updatedConv);
      setSpeakerMessage(
        `Updated message #${seq} speaker to ${nextSpeaker} and re-analyzed conversation (${updatedConv.safety_status}).`
      );
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to update speaker label."
      );
    } finally {
      setSavingSeq(null);
    }
  }

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  // ---------------- RECORDING DETAIL VIEW ----------------
  if (selected) {
    const latestTrn =
      selected.transcriptions.length > 0
        ? selected.transcriptions[selected.transcriptions.length - 1]
        : null;

    const hasUnconfirmedSpeakers = linkedConv
      ? linkedConv.messages.some(
          (m) =>
            (m.speaker !== "AGENT" && m.speaker !== "CUSTOMER") ||
            m.speaker_source === "UNKNOWN" ||
            m.speaker_source === "HEURISTIC" ||
            m.speaker_source === "DIARIZATION"
        )
      : selected.speaker_strategy === "UNKNOWN" ||
        selected.speaker_strategy === "DIARIZATION" ||
        selected.speaker_strategy.startsWith("ALTERNATING");

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => {
              stopPolling();
              setSelected(null);
              setLinkedConv(null);
              setSpeakerMessage("");
            }}
            className="flex items-center gap-2 text-sm text-blue-400 hover:text-blue-300"
          >
            <ArrowLeft size={17} />
            Back to audio recordings
          </button>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={() => openRecording(selected.id)}
              disabled={loadingDetail}
              className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw
                size={15}
                className={loadingDetail ? "animate-spin" : ""}
              />
              Refresh
            </button>

            {selected.status === "FAILED" && (
              <button
                type="button"
                onClick={() => handleRetry(selected.id)}
                disabled={retrying}
                className="flex items-center gap-2 rounded-lg bg-amber-600 px-4 py-2 text-sm font-semibold text-white hover:bg-amber-500 disabled:opacity-50"
              >
                <RotateCcw
                  size={15}
                  className={retrying ? "animate-spin" : ""}
                />
                {retrying ? "Retrying..." : "Retry Transcription"}
              </button>
            )}

            {selected.conversation_id && onOpenConversation && (
              <button
                type="button"
                onClick={() => onOpenConversation(selected.conversation_id!)}
                className="flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-500"
              >
                <ExternalLink size={15} />
                Open Conversation
              </button>
            )}
          </div>
        </div>

        {notice && (
          <div className="rounded-xl border border-blue-500/30 bg-blue-500/10 p-4 text-sm text-blue-200">
            {notice}
          </div>
        )}

        {error && (
          <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
            {error}
          </div>
        )}

        {/* SUMMARY CARD */}
        <div className={`${panel} p-6`}>
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <p className={`text-xs uppercase tracking-wider ${muted}`}>
                Audio Recording
              </p>
              <h2 className="mt-2 break-all text-xl font-bold">
                {selected.filename}
              </h2>
              <p className={`mt-1 text-xs ${muted}`}>
                ID: {selected.id} · Uploaded{" "}
                {new Date(selected.created_at).toLocaleString()}
              </p>
            </div>

            <div className="flex flex-wrap gap-2">
              <span
                className={`rounded-full border px-3 py-1 text-xs font-semibold ${statusBadge(
                  selected.status
                )}`}
              >
                {selected.status}
              </span>
              {linkedConv && (
                <span
                  className={`rounded-full border px-3 py-1 text-xs font-semibold ${statusBadge(
                    linkedConv.safety_status
                  )}`}
                >
                  Safety: {linkedConv.safety_status}
                </span>
              )}
            </div>
          </div>

          <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg bg-slate-900/70 p-4">
              <p className={`text-xs ${muted}`}>FORMAT & SIZE</p>
              <p className="mt-2 text-lg font-bold">
                {selected.format.toUpperCase()} · {formatBytes(selected.size_bytes)}
              </p>
            </div>
            <div className="rounded-lg bg-slate-900/70 p-4">
              <p className={`text-xs ${muted}`}>DURATION</p>
              <p className="mt-2 text-lg font-bold">
                {formatDuration(selected.duration_s)}
              </p>
            </div>
            <div className="rounded-lg bg-slate-900/70 p-4">
              <p className={`text-xs ${muted}`}>SPEAKER STRATEGY</p>
              <p className="mt-2 break-all text-sm font-semibold text-blue-300">
                {selected.speaker_strategy}
              </p>
            </div>
            <div className="rounded-lg bg-slate-900/70 p-4">
              <p className={`text-xs ${muted}`}>LINKED CONVERSATION</p>
              <p className="mt-2 break-all text-sm font-semibold text-slate-200">
                {selected.conversation_id ?? "Pending"}
              </p>
            </div>
          </div>

          {selected.error && (
            <div className="mt-5 rounded-lg border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
              <p className="font-semibold">Transcription Error</p>
              <p className="mt-1 break-words">{selected.error}</p>
            </div>
          )}
        </div>

        {/* SPEAKER ATTRIBUTION WARNING */}
        {hasUnconfirmedSpeakers && (
          <div className="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
            <AlertTriangle size={20} className="mt-0.5 shrink-0 text-amber-400" />
            <div>
              <p className="font-semibold">
                Speaker Roles Unconfirmed — Manual Role Assignment Required
              </p>
              <p className="mt-1 text-amber-200/80">
                {selected.speaker_strategy === "DIARIZATION"
                  ? "Automatic diarization separates voices into neutral labels (SPEAKER_00, SPEAKER_01...) but does not determine who is AGENT vs CUSTOMER."
                  : selected.speaker_strategy === "UNKNOWN"
                  ? "Segments were recorded with speaker strategy UNKNOWN."
                  : `Segments were assigned using heuristic strategy ${selected.speaker_strategy}.`}{" "}
                Unconfirmed speaker labels (DIARIZATION, HEURISTIC, or UNKNOWN)
                never clear a conversation as SAFE until confirmed as AGENT or
                CUSTOMER below.
              </p>
            </div>
          </div>
        )}

        {latestTrn?.diarization_status === "FAILED" && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
            <p className="font-semibold">
              Diarization Unavailable / Failed (Transcription Preserved)
            </p>
            <p className="mt-1 text-xs text-amber-200/80">
              {latestTrn.diarization_error ||
                "Speaker diarization failed; segments fell back safely to UNKNOWN."}
            </p>
          </div>
        )}

        {/* TRANSCRIPTION DETAILS */}
        <div className={`${panel} p-6`}>
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <h3 className="text-lg font-semibold">
                Transcription & Speaker Review
              </h3>
              {latestTrn ? (
                <p className={`mt-1 text-xs ${muted}`}>
                  Engine: {latestTrn.engine} ({latestTrn.model_name}) · Status:{" "}
                  {latestTrn.status} · Language:{" "}
                  {latestTrn.language ? latestTrn.language.toUpperCase() : "N/A"}
                  {latestTrn.language_probability !== null &&
                    ` (${(latestTrn.language_probability * 100).toFixed(1)}% confidence)`}
                  {latestTrn.duration_ms !== null &&
                    ` · ${latestTrn.duration_ms} ms`}
                  {latestTrn.diarization_status &&
                    ` · Diarization: ${latestTrn.diarization_status}`}
                  {latestTrn.diarization_speakers !== null &&
                    latestTrn.diarization_speakers !== undefined &&
                    ` (${latestTrn.diarization_speakers} speaker(s) detected)`}
                  {` · Attempt(s): ${latestTrn.attempts}`}
                </p>
              ) : (
                <p className={`mt-1 text-xs ${muted}`}>
                  Waiting for transcription job...
                </p>
              )}
            </div>

            {linkedConv && (
              <div className="flex items-center gap-2">
                <label className={`text-xs ${muted}`} htmlFor="audio-reviewer">
                  Reviewer:
                </label>
                <input
                  id="audio-reviewer"
                  value={reviewer}
                  onChange={(e) => setReviewer(e.target.value)}
                  maxLength={64}
                  className="w-36 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 outline-none focus:border-blue-500"
                />
              </div>
            )}
          </div>

          {speakerMessage && (
            <div className="mt-4 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-sm text-emerald-300">
              {speakerMessage}
            </div>
          )}

          {selected.status === "UPLOADED" || selected.status === "PROCESSING" ? (
            <div className="mt-6 flex items-center gap-3 rounded-lg border border-slate-800 bg-slate-900/60 p-5 text-sm text-slate-300">
              <RefreshCw size={18} className="animate-spin text-blue-400" />
              Preprocessing audio with FFmpeg and transcribing with Whisper...
            </div>
          ) : linkedConv && linkedConv.messages.length > 0 ? (
            <div className="mt-5 space-y-4">
              {linkedConv.messages.map((msg) => (
                <div
                  key={msg.id}
                  className="rounded-lg border border-slate-800 bg-slate-900/60 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-blue-300">
                        {msg.speaker}
                      </span>
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${speakerBadge(
                          msg.speaker_source
                        )}`}
                      >
                        {msg.speaker_source}
                      </span>
                      {formatConfidence(msg.speaker_confidence) && (
                        <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                          {formatConfidence(msg.speaker_confidence)} conf
                        </span>
                      )}
                      <span className={`text-xs ${muted}`}>
                        Segment #{msg.seq} · {formatTimestamp(msg.start_s)} –{" "}
                        {formatTimestamp(msg.end_s)}
                      </span>
                    </div>

                    <div className="flex items-center gap-2">
                      <select
                        aria-label={`Speaker for segment ${msg.seq}`}
                        value={draftSpeakers[msg.seq] ?? msg.speaker}
                        onChange={(e) =>
                          setDraftSpeakers((prev) => ({
                            ...prev,
                            [msg.seq]: e.target.value as SpeakerLabel,
                          }))
                        }
                        className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                      >
                        <option value="AGENT">AGENT</option>
                        <option value="CUSTOMER">CUSTOMER</option>
                        <option value="UNKNOWN">UNKNOWN</option>
                      </select>
                      <button
                        type="button"
                        onClick={() => handleSpeakerUpdate(msg.seq)}
                        disabled={savingSeq === msg.seq}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-50"
                      >
                        <UserCheck size={14} />
                        {savingSeq === msg.seq ? "Saving..." : "Confirm"}
                      </button>
                    </div>
                  </div>

                  <p className="mt-3 whitespace-pre-wrap text-sm leading-6 text-slate-200">
                    {msg.text}
                  </p>

                  {msg.redaction_count > 0 && (
                    <p className="mt-2 text-xs text-amber-400">
                      {msg.redaction_count} sensitive item(s) redacted prior to
                      storage
                    </p>
                  )}
                </div>
              ))}
            </div>
          ) : latestTrn && latestTrn.segments.length > 0 ? (
            <div className="mt-5 space-y-3">
              {latestTrn.segments.map((seg, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-800 bg-slate-900/60 p-4"
                >
                  <div className="flex flex-wrap justify-between gap-2 text-xs">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-blue-300">
                        {(seg.speaker || "UNKNOWN").toUpperCase()}
                      </span>
                      {seg.speaker_source && (
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] ${speakerBadge(
                            seg.speaker_source
                          )}`}
                        >
                          {seg.speaker_source}
                        </span>
                      )}
                      {formatConfidence(seg.speaker_confidence) && (
                        <span className="rounded-full bg-slate-800 px-2 py-0.5 text-[11px] text-slate-300">
                          {formatConfidence(seg.speaker_confidence)} conf
                        </span>
                      )}
                    </div>
                    <span className={muted}>
                      Segment #{idx} · {formatTimestamp(seg.start_s)} –{" "}
                      {formatTimestamp(seg.end_s)}
                    </span>
                  </div>
                  <p className="mt-2 text-sm text-slate-200">{seg.text}</p>
                </div>
              ))}
            </div>
          ) : (
            <p className={`mt-5 text-sm ${muted}`}>
              No transcription segments stored for this recording.
            </p>
          )}
        </div>
      </div>
    );
  }

  // ---------------- MAIN AUDIO PIPELINE VIEW ----------------
  return (
    <div className="space-y-8">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="mb-2 text-sm text-slate-500">
            Safety Intelligence / Audio Pipeline
          </p>
          <h2 className="text-3xl font-bold">Audio Upload & Transcription</h2>
          <p className={`mt-2 text-sm ${muted}`}>
            Upload WAV or MP3 call recordings for FFmpeg preprocessing, Whisper
            transcription, redaction, and safety analysis.
          </p>
        </div>

        <button
          type="button"
          onClick={() => {
            loadPipelineStatus();
            loadRecordings();
          }}
          disabled={loadingList}
          className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw size={15} className={loadingList ? "animate-spin" : ""} />
          Refresh
        </button>
      </header>

      {/* CAPABILITY BANNER */}
      {pipelineStatus && (
        <div className={`${panel} p-5`}>
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-4 text-xs">
              <span className="inline-flex items-center gap-1.5 text-slate-200">
                {pipelineStatus.ffmpeg ? (
                  <CheckCircle2 size={15} className="text-emerald-400" />
                ) : (
                  <XCircle size={15} className="text-red-400" />
                )}
                FFmpeg
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-200">
                {pipelineStatus.ffprobe ? (
                  <CheckCircle2 size={15} className="text-emerald-400" />
                ) : (
                  <XCircle size={15} className="text-red-400" />
                )}
                FFprobe
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-200">
                {pipelineStatus.faster_whisper_installed ? (
                  <CheckCircle2 size={15} className="text-emerald-400" />
                ) : (
                  <XCircle size={15} className="text-red-400" />
                )}
                Whisper ({pipelineStatus.configured_model} ·{" "}
                {pipelineStatus.device}/{pipelineStatus.compute_type})
              </span>
              <span className="inline-flex items-center gap-1.5 text-slate-200">
                {pipelineStatus.diarization_available ? (
                  <CheckCircle2 size={15} className="text-emerald-400" />
                ) : (
                  <XCircle size={15} className="text-amber-400" />
                )}
                Diarization ({pipelineStatus.diarization_backend || "sherpa-onnx"})
              </span>
              <span className="text-slate-400">
                Cached models: {pipelineStatus.models_on_disk.length}
              </span>
            </div>

            <span className="inline-flex items-center gap-1.5 text-xs text-amber-300">
              <Info size={14} />
              {pipelineStatus.diarization}
            </span>
          </div>
        </div>
      )}

      {/* UPLOAD SECTION */}
      <section className={`${panel} p-6`}>
        <div className="mb-5 flex items-center gap-3">
          <div className="rounded-lg bg-blue-500/15 p-2.5">
            <Mic size={20} className="text-blue-400" />
          </div>
          <div>
            <h3 className="text-lg font-semibold">Upload Audio Recording</h3>
            <p className={`text-sm ${muted}`}>
              Accepted formats: .wav and .mp3 (up to 50 MB).
            </p>
          </div>
        </div>

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const dropped = e.dataTransfer.files?.[0] ?? null;
            handleChosenFile(dropped);
          }}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition ${
            dragActive
              ? "border-blue-400 bg-blue-500/10"
              : "border-slate-700 bg-slate-900/50 hover:border-slate-500"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,.mp3,audio/wav,audio/mpeg"
            className="hidden"
            onChange={(e) => handleChosenFile(e.target.files?.[0] ?? null)}
          />
          <Upload size={28} className="mx-auto text-blue-400" />
          <p className="mt-3 text-sm font-medium text-slate-200">
            Drag and drop a WAV or MP3 file here, or click to browse
          </p>
          <p className={`mt-1 text-xs ${muted}`}>
            Raw credentials spoken in audio are redacted before storage.
          </p>
        </div>

        {selectedFile && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-700 bg-slate-900/70 p-4">
            <div className="flex items-center gap-3">
              <FileAudio size={20} className="text-blue-400" />
              <div>
                <p className="text-sm font-semibold text-slate-100">
                  {selectedFile.name}
                </p>
                <p className={`text-xs ${muted}`}>
                  Format: {detectedFormat(selectedFile.name)} · Size:{" "}
                  {formatBytes(selectedFile.size)}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => handleChosenFile(null)}
              aria-label="Clear selected file"
              className="rounded-lg border border-slate-700 p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
            >
              <X size={15} />
            </button>
          </div>
        )}

        <div className="mt-5 grid gap-4 md:grid-cols-[1fr_auto] md:items-end">
          <div>
            <label
              htmlFor="speaker-strategy"
              className="mb-2 block text-sm font-medium text-slate-300"
            >
              Speaker Attribution Strategy
            </label>
            <select
              id="speaker-strategy"
              value={speakerStrategy}
              onChange={(e) =>
                setSpeakerStrategy(e.target.value as SpeakerStrategy)
              }
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-slate-100 outline-none focus:border-blue-500"
            >
              {STRATEGY_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
            <p className="mt-1.5 text-xs text-slate-400">
              {
                STRATEGY_OPTIONS.find((o) => o.value === speakerStrategy)?.hint
              }
            </p>
          </div>

          <button
            type="button"
            onClick={handleUpload}
            disabled={uploading || !selectedFile}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {uploading ? (
              <RefreshCw size={16} className="animate-spin" />
            ) : (
              <Upload size={16} />
            )}
            {uploading ? `Uploading ${uploadProgress}%` : "Upload & Transcribe"}
          </button>
        </div>

        {uploading && (
          <div className="mt-4">
            <div className="mb-1 flex justify-between text-xs text-slate-400">
              <span>Uploading audio to backend...</span>
              <span>{uploadProgress}%</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-blue-500 transition-all"
                style={{ width: `${uploadProgress}%` }}
              />
            </div>
          </div>
        )}

        {uploadError && (
          <div className="mt-4 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-300">
            {uploadError}
          </div>
        )}

        {notice && (
          <div className="mt-4 rounded-lg border border-blue-500/30 bg-blue-500/10 p-3 text-sm text-blue-200">
            {notice}
          </div>
        )}
      </section>

      {/* RECORDINGS LIST */}
      <section className={`${panel} overflow-hidden`}>
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-5 py-4">
          <div>
            <h3 className="font-semibold">Audio Recordings</h3>
            <p className={`mt-1 text-xs ${muted}`}>
              {total} recording(s) · Click a row to inspect transcription and
              confirm speakers
            </p>
          </div>

          <select
            value={statusFilter}
            onChange={(e) => {
              setPage(1);
              setStatusFilter(e.target.value);
            }}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-200"
          >
            <option value="ALL">All statuses</option>
            <option value="UPLOADED">Uploaded</option>
            <option value="PROCESSING">Processing</option>
            <option value="TRANSCRIBED">Transcribed</option>
            <option value="FAILED">Failed</option>
          </select>
        </div>

        {error && (
          <div className="m-5 rounded-lg border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
            {error}
          </div>
        )}

        {loadingList ? (
          <p className={`p-8 text-center text-sm ${muted}`}>
            Loading audio recordings...
          </p>
        ) : recordings.length === 0 ? (
          <div className="p-10 text-center">
            <FileAudio size={34} className="mx-auto text-slate-500" />
            <p className="mt-3 font-semibold text-slate-200">
              No audio recordings found
            </p>
            <p className={`mt-1 text-sm ${muted}`}>
              Upload a WAV or MP3 file above to start transcription.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[780px] text-left text-sm">
              <thead className="bg-slate-900/70 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-5 py-4">Filename</th>
                  <th className="px-5 py-4">Uploaded</th>
                  <th className="px-5 py-4">Duration</th>
                  <th className="px-5 py-4">Processing Status</th>
                  <th className="px-5 py-4">Transcription</th>
                  <th className="px-5 py-4">Conversation</th>
                </tr>
              </thead>
              <tbody>
                {recordings.map((rec) => {
                  const latest =
                    rec.transcriptions.length > 0
                      ? rec.transcriptions[rec.transcriptions.length - 1]
                      : null;

                  return (
                    <tr
                      key={rec.id}
                      onClick={() => openRecording(rec.id)}
                      className="cursor-pointer border-t border-slate-800 hover:bg-slate-800/50"
                    >
                      <td className="px-5 py-4">
                        <p className="font-medium text-blue-300">
                          {rec.filename}
                        </p>
                        <p className={`mt-1 text-xs ${muted}`}>
                          {rec.format.toUpperCase()} ·{" "}
                          {formatBytes(rec.size_bytes)} · {rec.speaker_strategy}
                        </p>
                      </td>
                      <td className="whitespace-nowrap px-5 py-4 text-xs text-slate-400">
                        <span className="inline-flex items-center gap-1.5">
                          <Clock size={13} />
                          {new Date(rec.created_at).toLocaleString()}
                        </span>
                      </td>
                      <td className="px-5 py-4 text-slate-200">
                        {formatDuration(rec.duration_s)}
                      </td>
                      <td className="px-5 py-4">
                        <span
                          className={`rounded-full border px-2.5 py-1 text-xs font-medium ${statusBadge(
                            rec.status
                          )}`}
                        >
                          {rec.status}
                        </span>
                      </td>
                      <td className="px-5 py-4">
                        {latest ? (
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span
                              className={`rounded-full border px-2.5 py-1 text-xs font-medium ${statusBadge(
                                latest.status
                              )}`}
                            >
                              {latest.status}
                            </span>
                            {latest.diarization_status &&
                              latest.diarization_status !== "SKIPPED" && (
                                <span className="text-xs text-slate-400">
                                  · {latest.diarization_speakers ?? 0} spk ({latest.diarization_status})
                                </span>
                              )}
                          </div>
                        ) : (
                          <span className={`text-xs ${muted}`}>PENDING</span>
                        )}
                      </td>
                      <td className="px-5 py-4">
                        {rec.conversation_id ? (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              if (onOpenConversation) {
                                onOpenConversation(rec.conversation_id!);
                              } else {
                                openRecording(rec.id);
                              }
                            }}
                            className="inline-flex items-center gap-1 text-xs font-medium text-blue-400 hover:text-blue-300"
                          >
                            <ShieldAlert size={13} />
                            {rec.conversation_id}
                          </button>
                        ) : (
                          <span className={`text-xs ${muted}`}>—</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        <div className="flex items-center justify-between border-t border-slate-800 px-5 py-4">
          <span className={`text-xs ${muted}`}>
            Page {page} of {totalPages} · {total} recording(s)
          </span>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              disabled={page <= 1 || loadingList}
              className="rounded-lg border border-slate-700 p-2 disabled:opacity-30"
            >
              <ChevronLeft size={17} />
            </button>
            <button
              type="button"
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              disabled={page >= totalPages || loadingList}
              className="rounded-lg border border-slate-700 p-2 disabled:opacity-30"
            >
              <ChevronRight size={17} />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}
