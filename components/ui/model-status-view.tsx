"use client";

import { useCallback, useEffect, useState } from "react";
import type { LucideIcon } from "lucide-react";

import {
  Cpu,
  Database,
  Activity,
  RefreshCw,
  BrainCircuit,
  Server,
  CheckCircle2,
  XCircle,
  FlaskConical,
  Clock,
  HardDrive,
} from "lucide-react";

import { API_BASE_URL as API } from "@/lib/api";

type JsonData = Record<string, unknown>;

async function apiRequest<T>(
  path: string,
  method = "GET"
): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    method,
    cache: "no-store",
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed: ${response.status}`);
  }

  return response.json();
}

function formatValue(value: unknown): string {
  if (value === null || value === undefined) return "N/A";
  if (typeof value === "boolean") return value ? "Enabled" : "Disabled";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function StatusBadge({ active }: { active: boolean }) {
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs ${
        active
          ? "bg-emerald-950 text-emerald-400"
          : "bg-red-950 text-red-400"
      }`}
    >
      {active ? <CheckCircle2 size={13} /> : <XCircle size={13} />}
      {active ? "AVAILABLE" : "UNAVAILABLE"}
    </span>
  );
}

function DataCard({
  title,
  value,
  icon: Icon,
  subtitle,
}: {
  title: string;
  value: string;
  icon: LucideIcon;
  subtitle?: string;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-[#101c2b] p-5">
      <div className="flex items-center justify-between">
        <p className="text-sm text-slate-400">{title}</p>
        <Icon size={21} className="text-blue-400" />
      </div>

      <p className="mt-4 break-all text-2xl font-bold">{value}</p>

      {subtitle && (
        <p className="mt-2 text-xs text-slate-500">{subtitle}</p>
      )}
    </div>
  );
}

function JsonPanel({
  title,
  data,
}: {
  title: string;
  data: unknown;
}) {
  return (
    <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#101c2b]">
      <div className="border-b border-slate-800 px-5 py-4">
        <h3 className="font-semibold">{title}</h3>
      </div>

      <pre className="max-h-[420px] overflow-auto p-5 text-xs leading-6 text-slate-300">
        {JSON.stringify(data, null, 2)}
      </pre>
    </div>
  );
}

export default function ModelStatusView() {
  const [model, setModel] = useState<JsonData | null>(null);
  const [metrics, setMetrics] = useState<JsonData | null>(null);
  const [testReport, setTestReport] = useState<JsonData | null>(null);

  const [loading, setLoading] = useState(true);
  const [reloading, setReloading] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const loadData = useCallback(async () => {
    setLoading(true);
    setError("");

    const results = await Promise.allSettled([
      apiRequest<JsonData>("/ml/model"),
      apiRequest<JsonData>("/monitoring/metrics"),
      apiRequest<JsonData>("/tests/report"),
    ]);

    setModel(
      results[0].status === "fulfilled" ? results[0].value : null
    );

    setMetrics(
      results[1].status === "fulfilled" ? results[1].value : null
    );

    setTestReport(
      results[2].status === "fulfilled" ? results[2].value : null
    );

    const failures = results.filter(
      (result) => result.status === "rejected"
    ).length;

    if (failures === 3) {
      setError("Unable to retrieve model and monitoring information.");
    } else if (failures > 0) {
      setError(
        `${failures} monitoring endpoint(s) could not be reached. Available information is still displayed.`
      );
    }

    setLoading(false);
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  async function reloadModel() {
    if (!window.confirm("Reload the machine-learning classifier?")) {
      return;
    }

    setReloading(true);
    setMessage("");
    setError("");

    try {
      const result = await apiRequest<JsonData>(
        "/ml/reload",
        "POST"
      );

      setModel(result);
      setMessage("Classifier reload request completed successfully.");

      await loadData();
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Classifier reload failed."
      );
    } finally {
      setReloading(false);
    }
  }

  const ml = (metrics?.ml ?? {}) as JsonData;
  const llm = (metrics?.llm ?? {}) as JsonData;
  const process = (metrics?.process ?? {}) as JsonData;
  const system = (metrics?.system ?? {}) as JsonData;
  const database = (metrics?.database ?? {}) as JsonData;

  const testAvailable = testReport?.available === true;

  return (
    <div className="min-h-screen space-y-8 bg-[#080d18] p-6 text-slate-100 md:p-10">
      {/* HEADER */}
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="mb-2 text-sm text-slate-500">
            Safety Intelligence / Model Status
          </p>

          <h1 className="text-3xl font-bold">
            Model & System Health
          </h1>

          <p className="mt-2 text-sm text-slate-400">
            Monitor classifier availability, system resources and test reports.
          </p>
        </div>

        <div className="flex gap-3">
          <button
            onClick={loadData}
            disabled={loading}
            className="flex items-center gap-2 rounded-lg border border-slate-700 px-4 py-3 text-sm hover:bg-slate-800 disabled:opacity-50"
          >
            <RefreshCw
              size={16}
              className={loading ? "animate-spin" : ""}
            />
            Refresh
          </button>

          <button
            onClick={reloadModel}
            disabled={reloading}
            className="flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-3 text-sm font-semibold hover:bg-blue-500 disabled:opacity-50"
          >
            <BrainCircuit
              size={16}
              className={reloading ? "animate-spin" : ""}
            />
            {reloading ? "Reloading..." : "Reload Model"}
          </button>
        </div>
      </header>

      {/* MESSAGES */}
      {error && (
        <div className="rounded-lg border border-red-500/30 bg-red-950/30 p-4 text-sm text-red-300">
          {error}
        </div>
      )}

      {message && (
        <div className="rounded-lg border border-emerald-500/30 bg-emerald-950/30 p-4 text-sm text-emerald-300">
          {message}
        </div>
      )}

      {loading && (
        <p className="text-sm text-slate-400">
          Retrieving system information...
        </p>
      )}

      {/* STATUS CARDS */}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <DataCard
          title="ML Classifier"
          value={
            model
              ? formatValue(model.available ?? ml.available)
              : "Unavailable"
          }
          icon={BrainCircuit}
          subtitle="Classifier availability"
        />

        <DataCard
          title="Database"
          value={database.ok === true ? "Connected" : "Unavailable"}
          icon={Database}
          subtitle={`Latency: ${formatValue(database.latency_ms)} ms`}
        />

        <DataCard
          title="Process Memory"
          value={`${formatValue(process.memory_mb)} MB`}
          icon={HardDrive}
          subtitle="Backend process memory"
        />

        <DataCard
          title="System CPU"
          value={`${formatValue(system.cpu_percent)}%`}
          icon={Cpu}
          subtitle={`${formatValue(system.cpus)} CPU cores`}
        />
      </div>

      {/* CLASSIFIER */}
      <section className="rounded-xl border border-slate-800 bg-[#101c2b] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <BrainCircuit className="text-blue-400" size={25} />

            <div>
              <h2 className="text-lg font-semibold">
                Machine Learning Classifier
              </h2>

              <p className="text-sm text-slate-400">
                Model metadata and evaluation information
              </p>
            </div>
          </div>

          <StatusBadge
            active={
              model?.available === true ||
              ml.available === true
            }
          />
        </div>

        {model ? (
          <div className="mt-6">
            <JsonPanel
              title="Classifier Information"
              data={model}
            />
          </div>
        ) : (
          <p className="mt-5 text-sm text-slate-500">
            Classifier information is currently unavailable.
          </p>
        )}
      </section>

      {/* SYSTEM MONITORING */}
      <section>
        <div className="mb-5">
          <h2 className="text-xl font-semibold">
            System Monitoring
          </h2>

          <p className="mt-1 text-sm text-slate-400">
            Live information returned by the backend monitoring endpoint.
          </p>
        </div>

        <div className="grid gap-5 xl:grid-cols-2">
          <JsonPanel title="Backend Process" data={process} />
          <JsonPanel title="System Resources" data={system} />
          <JsonPanel title="Database Health" data={database} />
          <JsonPanel
            title="Request Metrics"
            data={metrics?.requests ?? {}}
          />
        </div>
      </section>

      {/* LLM STATUS */}
      <section className="rounded-xl border border-slate-800 bg-[#101c2b] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <Server className="text-purple-400" size={23} />

            <div>
              <h2 className="font-semibold">LLM Evaluator</h2>
              <p className="text-sm text-slate-400">
                Optional external language-model evaluator status & configuration
              </p>
            </div>
          </div>

          {(() => {
            const enabled = llm.enabled === true;
            const configured = llm.configured === true;
            const available = llm.available === true && llm.verified === true;
            const hasError =
              typeof llm.last_error === "string" && llm.last_error.length > 0;

            let label = "DISABLED";
            let badgeStyle = "bg-slate-800 text-slate-300";
            if (enabled && !configured) {
              label = "INCOMPLETE CONFIG";
              badgeStyle = "bg-amber-950 text-amber-300";
            } else if (enabled && available) {
              label = "OPERATIONAL (VERIFIED)";
              badgeStyle = "bg-emerald-950 text-emerald-400";
            } else if (enabled && hasError) {
              label = "UNAVAILABLE";
              badgeStyle = "bg-red-950 text-red-400";
            } else if (enabled && configured) {
              label = "CONFIGURED (UNVERIFIED)";
              badgeStyle = "bg-amber-950 text-amber-300";
            }

            return (
              <span
                className={`inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium ${badgeStyle}`}
              >
                {available ? (
                  <CheckCircle2 size={13} />
                ) : (
                  <XCircle size={13} />
                )}
                {label}
              </span>
            );
          })()}
        </div>

        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-slate-800 bg-[#0d1726] p-4">
            <p className="text-xs text-slate-500">Enabled</p>
            <p className="mt-2 font-semibold">{formatValue(llm.enabled)}</p>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#0d1726] p-4">
            <p className="text-xs text-slate-500">Configuration Status</p>
            <p className="mt-2 font-semibold">
              {formatValue(llm.configuration_status)}
            </p>
            {Array.isArray(llm.missing_fields) &&
              llm.missing_fields.length > 0 && (
                <p className="mt-1 text-xs text-amber-400">
                  Missing: {llm.missing_fields.join(", ")}
                </p>
              )}
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#0d1726] p-4">
            <p className="text-xs text-slate-500">Provider Availability</p>
            <p className="mt-2 font-semibold">
              {llm.available === true && llm.verified === true
                ? "Verified Operational"
                : llm.enabled === true
                  ? "Not Verified / Unavailable"
                  : "Disabled"}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Provider: {formatValue(llm.provider)}
              {llm.model ? ` · Model: ${formatValue(llm.model)}` : ""}
            </p>
          </div>

          <div className="rounded-lg border border-slate-800 bg-[#0d1726] p-4">
            <p className="text-xs text-slate-500">Last Evaluation Status</p>
            <p className="mt-2 font-semibold">
              {llm.last_evaluation_status
                ? formatValue(llm.last_evaluation_status)
                : "No calls recorded"}
            </p>
            {llm.last_latency_ms !== null &&
              llm.last_latency_ms !== undefined && (
                <p className="mt-1 text-xs text-slate-500">
                  Latency: {formatValue(llm.last_latency_ms)} ms
                </p>
              )}
          </div>
        </div>

        {typeof llm.last_error === "string" && llm.last_error.length > 0 && (
          <div className="mt-4 rounded-lg border border-red-500/30 bg-red-950/30 p-3 text-xs text-red-300">
            Last LLM error: {llm.last_error}
          </div>
        )}

        <p className="mt-5 text-xs text-slate-500">
          Availability is reported as operational only after a real provider
          evaluation succeeds. API keys and endpoint credentials are never
          exposed.
        </p>
      </section>

      {/* AUTOMATED TEST REPORT */}
      <section className="rounded-xl border border-slate-800 bg-[#101c2b] p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <FlaskConical className="text-emerald-400" size={24} />

            <div>
              <h2 className="font-semibold">Automated Test Report</h2>
              <p className="text-sm text-slate-400">
                Latest backend pytest report
              </p>
            </div>
          </div>

          <StatusBadge active={testAvailable} />
        </div>

        {testAvailable ? (
          <>
            <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {[
                { label: "Tests", value: testReport.tests },
                { label: "Failures", value: testReport.failures },
                { label: "Errors", value: testReport.errors },
                { label: "Skipped", value: testReport.skipped },
              ].map((item) => (
                <div
                  key={item.label}
                  className="rounded-lg border border-slate-800 bg-[#0d1726] p-4"
                >
                  <p className="text-sm text-slate-400">
                    {item.label}
                  </p>

                  <p className="mt-3 text-2xl font-bold">
                    {formatValue(item.value)}
                  </p>
                </div>
              ))}
            </div>

            <div className="mt-5">
              <JsonPanel
                title="Test Cases"
                data={testReport.cases ?? []}
              />
            </div>
          </>
        ) : (
          <p className="mt-5 text-sm text-amber-400">
            {formatValue(testReport?.message) !== "N/A"
              ? formatValue(testReport?.message)
              : "No automated test report is currently available."}
          </p>
        )}
      </section>

      {/* UPTIME */}
      <footer className="flex flex-wrap items-center gap-3 border-t border-slate-800 pt-5 text-xs text-slate-500">
        <Clock size={15} />
        Backend uptime: {formatValue(metrics?.uptime_s)} seconds

        <span className="mx-2">•</span>

        <Activity size={15} />
        Database dialect: {formatValue(database.dialect)}
      </footer>
    </div>
  );
}