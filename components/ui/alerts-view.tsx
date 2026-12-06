"use client";

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  ShieldAlert,
  ShieldCheck,
  RefreshCw,
  ArrowLeft,
  Clock,
  FileText,
  CheckCircle2,
  XCircle,
  History,
} from "lucide-react";

import {
  getAlerts,
  getAlert,
  reviewAlert,
  type Alert,
  type AlertDetail,
  type ReviewAction,
} from "@/lib/api";

const ACTIONS: ReviewAction[] = [
  "ACKNOWLEDGE",
  "ESCALATE",
  "CONFIRM",
  "FALSE_POSITIVE",
  "RESOLVE",
  "REOPEN",
];

function severityStyle(severity: string) {
  switch (severity.toUpperCase()) {
    case "CRITICAL":
      return "bg-red-500/15 text-red-400 border-red-500/30";
    case "HIGH":
      return "bg-orange-500/15 text-orange-400 border-orange-500/30";
    case "MEDIUM":
      return "bg-yellow-500/15 text-yellow-400 border-yellow-500/30";
    default:
      return "bg-slate-500/15 text-slate-400 border-slate-500/30";
  }
}

function statusStyle(status: string) {
  switch (status.toUpperCase()) {
    case "OPEN":
      return "bg-red-500/15 text-red-400";
    case "ESCALATED":
      return "bg-orange-500/15 text-orange-400";
    case "ACKNOWLEDGED":
      return "bg-blue-500/15 text-blue-400";
    case "CONFIRMED":
      return "bg-purple-500/15 text-purple-400";
    case "RESOLVED":
      return "bg-emerald-500/15 text-emerald-400";
    case "FALSE_POSITIVE":
      return "bg-slate-500/15 text-slate-400";
    default:
      return "bg-slate-500/15 text-slate-400";
  }
}

function formatDate(value: string) {
  return new Date(value).toLocaleString();
}

export default function AlertsView() {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [selectedAlert, setSelectedAlert] =
    useState<AlertDetail | null>(null);

  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [saving, setSaving] = useState(false);

  const [error, setError] = useState("");
  const [actionMessage, setActionMessage] = useState("");

  const [page, setPage] = useState(1);
  const [total, setTotal] = useState(0);

  const [statusFilter, setStatusFilter] = useState("ALL");
  const [severityFilter, setSeverityFilter] = useState("ALL");

  const [reviewer, setReviewer] = useState("Compliance Reviewer");
  const [reviewAction, setReviewAction] =
    useState<ReviewAction>("ACKNOWLEDGE");
  const [notes, setNotes] = useState("");

  const pageSize = 25;

  const loadAlerts = useCallback(async () => {
    setLoading(true);
    setError("");

    try {
      const result = await getAlerts(
        page,
        pageSize,
        statusFilter,
        severityFilter
      );

      setAlerts(result.items);
      setTotal(result.total);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to load alerts."
      );
    } finally {
      setLoading(false);
    }
  }, [page, statusFilter, severityFilter]);

  useEffect(() => {
    loadAlerts();
  }, [loadAlerts]);

  async function openAlert(alertId: string) {
    setDetailLoading(true);
    setError("");
    setActionMessage("");
    setNotes("");
    setReviewAction("ACKNOWLEDGE");

    try {
      const result = await getAlert(alertId);
      setSelectedAlert(result);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to load alert details."
      );
    } finally {
      setDetailLoading(false);
    }
  }

  async function submitReview() {
    if (!selectedAlert) return;

    if (!reviewer.trim()) {
      setActionMessage("Please enter a reviewer name.");
      return;
    }

    if (
      (reviewAction === "FALSE_POSITIVE" ||
        reviewAction === "REOPEN") &&
      notes.trim().length < 5
    ) {
      setActionMessage(
        "This action requires a justification of at least 5 characters."
      );
      return;
    }

    setSaving(true);
    setActionMessage("");

    try {
      await reviewAlert(
        selectedAlert.id,
        reviewAction,
        reviewer.trim(),
        notes.trim()
      );

      const updated = await getAlert(selectedAlert.id);

      setSelectedAlert(updated);
      setNotes("");
      setActionMessage(
        `Review recorded successfully. New status: ${updated.status}`
      );

      await loadAlerts();
    } catch (err) {
      setActionMessage(
        err instanceof Error ? err.message : "Review action failed."
      );
    } finally {
      setSaving(false);
    }
  }

  const openCount = alerts.filter(
    (a) => a.status === "OPEN"
  ).length;

  const criticalCount = alerts.filter(
    (a) => a.severity === "CRITICAL"
  ).length;

  const resolvedCount = alerts.filter(
    (a) => a.status === "RESOLVED"
  ).length;

  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <div className="space-y-7">

      {/* HEADER */}
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="mb-2 text-sm text-slate-500">
            Safety Intelligence / Alerts
          </p>

          <h2 className="text-3xl font-bold">Alert Management</h2>

          <p className="mt-2 text-sm text-slate-400">
            Review, investigate and manage detected safety incidents.
          </p>
        </div>

        <button
          onClick={loadAlerts}
          disabled={loading}
          className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm hover:bg-slate-800 disabled:opacity-50"
        >
          <RefreshCw
            size={16}
            className={loading ? "animate-spin" : ""}
          />
          Refresh
        </button>
      </header>

      {/* SUMMARY CARDS */}
      <div className="grid gap-4 sm:grid-cols-3">

        <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-5">
          <div className="flex items-center justify-between">
            <p className="text-sm text-slate-400">Total Alerts</p>
            <AlertTriangle className="text-blue-400" size={21} />
          </div>
          <p className="mt-4 text-3xl font-bold">{total}</p>
          <p className="mt-2 text-xs text-slate-500">
            Matching current filters
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-5">
          <div className="flex items-center justify-between">
            <p className="text-sm text-slate-400">Open Alerts</p>
            <ShieldAlert className="text-red-400" size={21} />
          </div>
          <p className="mt-4 text-3xl font-bold text-red-400">
            {openCount}
          </p>
          <p className="mt-2 text-xs text-slate-500">
            On this page
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-5">
          <div className="flex items-center justify-between">
            <p className="text-sm text-slate-400">Critical Alerts</p>
            <ShieldCheck className="text-orange-400" size={21} />
          </div>
          <p className="mt-4 text-3xl font-bold text-orange-400">
            {criticalCount}
          </p>
          <p className="mt-2 text-xs text-slate-500">
            Resolved on this page: {resolvedCount}
          </p>
        </div>

      </div>

      {/* FILTERS */}
      <div className="flex flex-wrap gap-3 rounded-xl border border-slate-800 bg-[#101a2b] p-5">

        <select
          value={statusFilter}
          onChange={(e) => {
            setPage(1);
            setStatusFilter(e.target.value);
            setSelectedAlert(null);
          }}
          className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-sm text-slate-200"
        >
          <option value="ALL">All statuses</option>
          <option value="OPEN">Open</option>
          <option value="ACKNOWLEDGED">Acknowledged</option>
          <option value="ESCALATED">Escalated</option>
          <option value="CONFIRMED">Confirmed</option>
          <option value="RESOLVED">Resolved</option>
          <option value="FALSE_POSITIVE">False Positive</option>
        </select>

        <select
          value={severityFilter}
          onChange={(e) => {
            setPage(1);
            setSeverityFilter(e.target.value);
            setSelectedAlert(null);
          }}
          className="rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-sm text-slate-200"
        >
          <option value="ALL">All severities</option>
          <option value="CRITICAL">Critical</option>
          <option value="HIGH">High</option>
          <option value="MEDIUM">Medium</option>
          <option value="LOW">Low</option>
        </select>

        <span className="self-center text-xs text-slate-500">
          {total} matching alerts
        </span>
      </div>

      {/* ERROR */}
      {error && (
        <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {/* DETAIL VIEW */}
      {selectedAlert ? (
        <div className="space-y-6">

          <button
            onClick={() => setSelectedAlert(null)}
            className="flex items-center gap-2 text-sm text-blue-400 hover:text-blue-300"
          >
            <ArrowLeft size={17} />
            Back to alerts
          </button>

          {/* ALERT DETAILS */}
          <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-6">

            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <p className="text-xs uppercase tracking-wider text-slate-500">
                  Alert ID
                </p>

                <h3 className="mt-2 break-all text-xl font-bold">
                  {selectedAlert.id}
                </h3>

                <p className="mt-2 text-sm text-slate-400">
                  Category: {selectedAlert.category}
                </p>
              </div>

              <div className="flex flex-wrap gap-2">
                <span
                  className={`rounded-full border px-3 py-1 text-xs font-semibold ${severityStyle(
                    selectedAlert.severity
                  )}`}
                >
                  {selectedAlert.severity}
                </span>

                <span
                  className={`rounded-full px-3 py-1 text-xs font-semibold ${statusStyle(
                    selectedAlert.status
                  )}`}
                >
                  {selectedAlert.status}
                </span>
              </div>
            </div>

            <div className="mt-7 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">

              <div className="rounded-lg bg-slate-900/70 p-4">
                <p className="text-xs text-slate-500">Risk Score</p>
                <p className="mt-2 text-2xl font-bold">
                  {selectedAlert.risk_score}
                </p>
              </div>

              <div className="rounded-lg bg-slate-900/70 p-4">
                <p className="text-xs text-slate-500">Detector</p>
                <p className="mt-2 text-lg font-semibold">
                  {selectedAlert.deterministic
                    ? "Deterministic"
                    : "Probabilistic"}
                </p>
              </div>

              <div className="rounded-lg bg-slate-900/70 p-4">
                <p className="text-xs text-slate-500">Analysis Version</p>
                <p className="mt-2 text-2xl font-bold">
                  {selectedAlert.analysis_version}
                </p>
              </div>

              <div className="rounded-lg bg-slate-900/70 p-4">
                <p className="text-xs text-slate-500">Data Type</p>
                <p className="mt-2 text-lg font-semibold">
                  {selectedAlert.is_demo ? "DEMO" : "NON-DEMO"}
                </p>
              </div>

            </div>

            <div className="mt-5">
              <p className="text-xs text-slate-500">
                Related Conversation
              </p>

              <p className="mt-2 break-all text-sm text-blue-400">
                {selectedAlert.conversation_id}
              </p>
            </div>

            <div className="mt-5">
              <p className="text-xs text-slate-500">
                Evidence
              </p>

              <div className="mt-2 rounded-lg border border-red-500/20 bg-red-500/5 p-5 text-sm leading-7 text-slate-200">
                {selectedAlert.evidence}
              </div>
            </div>

            <div className="mt-5 flex flex-wrap gap-6 text-xs text-slate-500">
              <span>
                Created: {formatDate(selectedAlert.created_at)}
              </span>
              <span>
                Updated: {formatDate(selectedAlert.updated_at)}
              </span>
            </div>

          </div>

          {/* HUMAN REVIEW */}
          <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-6">

            <h3 className="flex items-center gap-2 text-lg font-semibold">
              <ShieldCheck className="text-blue-400" size={21} />
              Human Review
            </h3>

            <p className="mt-2 text-sm text-slate-400">
              Record an investigation decision for this alert.
            </p>

            <div className="mt-6 grid gap-5 md:grid-cols-2">

              <div>
                <label className="mb-2 block text-sm text-slate-400">
                  Reviewer
                </label>

                <input
                  value={reviewer}
                  onChange={(e) => setReviewer(e.target.value)}
                  maxLength={64}
                  placeholder="Reviewer name"
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-sm outline-none focus:border-blue-500"
                />
              </div>

              <div>
                <label className="mb-2 block text-sm text-slate-400">
                  Review Action
                </label>

                <select
                  value={reviewAction}
                  onChange={(e) =>
                    setReviewAction(e.target.value as ReviewAction)
                  }
                  className="w-full rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-sm outline-none focus:border-blue-500"
                >
                  {ACTIONS.map((action) => (
                    <option key={action} value={action}>
                      {action.replace("_", " ")}
                    </option>
                  ))}
                </select>
              </div>

            </div>

            <div className="mt-5">
              <label className="mb-2 block text-sm text-slate-400">
                Review Notes
              </label>

              <textarea
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                maxLength={4000}
                rows={4}
                placeholder="Explain the reason for this review action..."
                className="w-full resize-y rounded-lg border border-slate-700 bg-slate-900 px-4 py-3 text-sm outline-none focus:border-blue-500"
              />

              <p className="mt-1 text-right text-xs text-slate-500">
                {notes.length}/4000 characters
              </p>
            </div>

            <button
              onClick={submitReview}
              disabled={saving || selectedAlert.status === "SUPERSEDED"}
              className="mt-5 flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-3 text-sm font-semibold text-white hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {saving ? (
                <RefreshCw size={16} className="animate-spin" />
              ) : (
                <CheckCircle2 size={17} />
              )}

              {saving ? "Submitting..." : "Submit Review"}
            </button>

            {actionMessage && (
              <p className="mt-4 text-sm text-blue-300">
                {actionMessage}
              </p>
            )}

            {selectedAlert.status === "SUPERSEDED" && (
              <p className="mt-3 text-sm text-amber-400">
                This alert was superseded by a newer analysis and is read-only.
              </p>
            )}

          </div>

          {/* REVIEW HISTORY */}
          <div className="rounded-xl border border-slate-800 bg-[#101a2b] p-6">

            <h3 className="flex items-center gap-2 text-lg font-semibold">
              <History className="text-purple-400" size={21} />
              Review History
            </h3>

            {selectedAlert.reviews.length === 0 ? (
              <p className="mt-5 text-sm text-slate-500">
                No human reviews recorded yet.
              </p>
            ) : (
              <div className="mt-5 space-y-4">
                {selectedAlert.reviews.map((review) => (
                  <div
                    key={review.id}
                    className="rounded-lg border border-slate-800 bg-slate-900/60 p-5"
                  >
                    <div className="flex flex-wrap justify-between gap-3">
                      <p className="font-semibold text-slate-200">
                        {review.action.replace("_", " ")}
                      </p>

                      <span className="text-xs text-slate-500">
                        {formatDate(review.created_at)}
                      </span>
                    </div>

                    <p className="mt-2 text-sm text-slate-400">
                      Reviewer: {review.reviewer}
                    </p>

                    <p className="mt-2 text-sm text-slate-300">
                      {review.notes || "No notes provided."}
                    </p>

                    <p className="mt-3 text-xs text-slate-500">
                      {review.previous_status} → {review.new_status}
                    </p>
                  </div>
                ))}
              </div>
            )}

          </div>

        </div>
      ) : (

        /* ALERT TABLE */
        <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#101a2b]">

          <div className="border-b border-slate-800 p-5">
            <h3 className="font-semibold">Detected Alerts</h3>

            <p className="mt-1 text-sm text-slate-500">
              Select an alert to inspect its evidence and review history.
            </p>
          </div>

          {loading ? (
            <div className="p-10 text-center text-slate-400">
              Loading alerts...
            </div>
          ) : alerts.length === 0 ? (
            <div className="p-10 text-center">
              <CheckCircle2
                className="mx-auto text-emerald-400"
                size={35}
              />

              <p className="mt-4 font-semibold">
                No alerts found
              </p>

              <p className="mt-2 text-sm text-slate-500">
                Try changing your filters.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">

              <table className="w-full min-w-[850px] text-left text-sm">

                <thead className="bg-slate-900/80 text-xs uppercase text-slate-500">
                  <tr>
                    <th className="px-5 py-4">Category</th>
                    <th className="px-5 py-4">Severity</th>
                    <th className="px-5 py-4">Risk</th>
                    <th className="px-5 py-4">Status</th>
                    <th className="px-5 py-4">Source</th>
                    <th className="px-5 py-4">Created</th>
                    <th className="px-5 py-4">Action</th>
                  </tr>
                </thead>

                <tbody>
                  {alerts.map((alert) => (
                    <tr
                      key={alert.id}
                      onClick={() => openAlert(alert.id)}
                      className="cursor-pointer border-t border-slate-800 transition hover:bg-slate-800/60"
                    >
                      <td className="px-5 py-5">
                        <p className="font-semibold text-slate-200">
                          {alert.category}
                        </p>
                        <p className="mt-1 text-xs text-slate-500">
                          {alert.id.slice(0, 18)}
                        </p>
                      </td>

                      <td className="px-5 py-5">
                        <span
                          className={`rounded-full border px-3 py-1 text-xs font-semibold ${severityStyle(
                            alert.severity
                          )}`}
                        >
                          {alert.severity}
                        </span>
                      </td>

                      <td className="px-5 py-5 font-semibold">
                        {alert.risk_score}
                      </td>

                      <td className="px-5 py-5">
                        <span
                          className={`rounded-full px-3 py-1 text-xs ${statusStyle(
                            alert.status
                          )}`}
                        >
                          {alert.status}
                        </span>
                      </td>

                      <td className="px-5 py-5 text-xs text-slate-400">
                        {alert.is_demo ? "DEMO" : "NON-DEMO"}
                      </td>

                      <td className="px-5 py-5 text-xs text-slate-400">
                        <span className="flex items-center gap-2">
                          <Clock size={14} />
                          {formatDate(alert.created_at)}
                        </span>
                      </td>

                      <td className="px-5 py-5">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            openAlert(alert.id);
                          }}
                          className="flex items-center gap-2 text-blue-400 hover:text-blue-300"
                        >
                          <FileText size={16} />
                          Review
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>

              </table>
            </div>
          )}

          {/* PAGINATION */}
          <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 p-5">

            <p className="text-xs text-slate-500">
              Page {page} of {totalPages} · {total} alerts
            </p>

            <div className="flex gap-2">
              <button
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                disabled={page <= 1 || loading}
                className="rounded-lg border border-slate-700 px-4 py-2 text-sm hover:bg-slate-800 disabled:opacity-30"
              >
                Previous
              </button>

              <button
                onClick={() =>
                  setPage((p) => Math.min(totalPages, p + 1))
                }
                disabled={page >= totalPages || loading}
                className="rounded-lg border border-slate-700 px-4 py-2 text-sm hover:bg-slate-800 disabled:opacity-30"
              >
                Next
              </button>
            </div>

          </div>

        </div>
      )}

    </div>
  );
}