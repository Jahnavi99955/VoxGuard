"use client";

import { useEffect, useState } from "react";
import {
  ShieldCheck,
  Plus,
  RefreshCw,
  Trash2,
  Edit,
  FlaskConical,
  Settings,
  Lock,
  CheckCircle2,
  XCircle,
  AlertTriangle,
} from "lucide-react";

import { API_BASE_URL as API } from "@/lib/api";

type Policy = {
  id: string;
  code: string;
  name: string;
  description: string;
  category: string;
  rule_type: string;
  patterns: string[];
  speaker_scope: string;
  severity: string;
  enabled: boolean;
  version: number;
  is_demo: boolean;
};

type Invariant = {
  id: string;
  name: string;
  description: string;
  verification_method: string;
  severity: string;
  enabled: boolean;
  passed: number;
  failed: number;
  inconclusive: number;
};

type SettingsData = {
  risk_config: {
    weights: Record<string, number>;
    critical_threshold: number;
    high_threshold: number;
    medium_threshold: number;
    additional_violation_factor: number;
    ambiguity_factor: number;
    version?: number;
  };
  runtime: Record<string, string | number | boolean>;
  note: string;
};

const panel =
  "rounded-xl border border-slate-800 bg-[#101c2b] p-6";

const input =
  "w-full rounded-lg border border-slate-700 bg-[#0d1726] px-4 py-3 text-sm text-slate-100 outline-none focus:border-blue-500";

const button =
  "inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-blue-500 disabled:opacity-50";

const secondaryButton =
  "inline-flex items-center justify-center gap-2 rounded-lg border border-slate-700 px-4 py-2.5 text-sm text-slate-200 hover:bg-slate-800";

async function request<T>(
  path: string,
  options: RequestInit = {}
): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...options,
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      ...options.headers,
    },
  });

  if (!response.ok) {
    const message = await response.text();
    throw new Error(message || `Request failed: ${response.status}`);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  return response.json();
}

export default function GovernanceView() {
  const [tab, setTab] = useState<
    "policies" | "invariants" | "risk" | "runtime"
  >("policies");

  const [policies, setPolicies] = useState<Policy[]>([]);
  const [invariants, setInvariants] = useState<Invariant[]>([]);
  const [settings, setSettings] = useState<SettingsData | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const [showForm, setShowForm] = useState(false);
  const [editingPolicy, setEditingPolicy] = useState<Policy | null>(null);

  const [form, setForm] = useState({
    code: "",
    name: "",
    description: "",
    category: "POLICY_VIOLATION",
    rule_type: "FORBIDDEN_PATTERN",
    patterns: "",
    speaker_scope: "AGENT",
    severity: "LOW",
    enabled: true,
    actor: "admin",
  });

  const [testText, setTestText] = useState("");
  const [testPatterns, setTestPatterns] = useState("");
  const [testResults, setTestResults] = useState<
    Array<{ pattern: string; matched: boolean; match: string | null }>
  >([]);

  const [riskForm, setRiskForm] = useState<{
    weights: Record<string, number>;
    critical_threshold: number;
    high_threshold: number;
    medium_threshold: number;
    additional_violation_factor: number;
    ambiguity_factor: number;
    actor: string;
  } | null>(null);

  async function loadData() {
    setLoading(true);
    setError("");

    try {
      const [policyData, invariantData, settingsData] =
        await Promise.all([
          request<Policy[]>("/policies"),
          request<Invariant[]>("/invariants"),
          request<SettingsData>("/settings"),
        ]);

      setPolicies(policyData);
      setInvariants(invariantData);
      setSettings(settingsData);

      setRiskForm({
        ...settingsData.risk_config,
        actor: "admin",
      });
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to load governance data."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadData();
  }, []);

  function openCreateForm() {
    setEditingPolicy(null);
    setForm({
      code: "",
      name: "",
      description: "",
      category: "POLICY_VIOLATION",
      rule_type: "FORBIDDEN_PATTERN",
      patterns: "",
      speaker_scope: "AGENT",
      severity: "LOW",
      enabled: true,
      actor: "admin",
    });
    setShowForm(true);
  }

  function openEditForm(policy: Policy) {
    setEditingPolicy(policy);
    setForm({
      code: policy.code,
      name: policy.name,
      description: policy.description,
      category: policy.category,
      rule_type: policy.rule_type,
      patterns: policy.patterns.join("\n"),
      speaker_scope: policy.speaker_scope,
      severity: policy.severity,
      enabled: policy.enabled,
      actor: "admin",
    });
    setShowForm(true);
  }

  async function savePolicy() {
    setError("");
    setSuccess("");

    const patterns = form.patterns
      .split("\n")
      .map((item) => item.trim())
      .filter(Boolean);

    if (!form.name.trim() || patterns.length === 0) {
      setError("Policy name and at least one regex pattern are required.");
      return;
    }

    const body = editingPolicy
      ? {
          name: form.name,
          description: form.description,
          category: form.category,
          patterns,
          speaker_scope: form.speaker_scope,
          severity: form.severity,
          enabled: form.enabled,
          actor: form.actor,
        }
      : {
          ...form,
          patterns,
        };

    try {
      if (editingPolicy) {
        await request(`/policies/${editingPolicy.id}`, {
          method: "PATCH",
          body: JSON.stringify(body),
        });
      } else {
        await request("/policies", {
          method: "POST",
          body: JSON.stringify(body),
        });
      }

      setShowForm(false);
      setSuccess(
        editingPolicy
          ? "Policy updated successfully."
          : "Policy created successfully."
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to save policy.");
    }
  }

  async function deletePolicy(policy: Policy) {
    if (!window.confirm(`Delete policy ${policy.code}?`)) return;

    try {
      await request(`/policies/${policy.id}`, {
        method: "DELETE",
      });
      setSuccess(`Policy ${policy.code} deleted.`);
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to delete policy.");
    }
  }

  async function togglePolicy(policy: Policy) {
    try {
      await request(`/policies/${policy.id}`, {
        method: "PATCH",
        body: JSON.stringify({
          enabled: !policy.enabled,
          actor: "admin",
        }),
      });

      setSuccess(
        `Policy ${policy.code} ${policy.enabled ? "disabled" : "enabled"}.`
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to update policy.");
    }
  }

  async function runPolicyTest() {
    setError("");
    setSuccess("");
    setTestResults([]);

    const patterns = testPatterns
      .split("\n")
      .map((item) => item.trim())
      .filter(Boolean);

    if (!testText.trim() || patterns.length === 0) {
      setError("Enter sample text and at least one regex pattern.");
      return;
    }

    try {
      const result = await request<{
        results: Array<{
          pattern: string;
          matched: boolean;
          match: string | null;
        }>;
      }>("/policies/test", {
        method: "POST",
        body: JSON.stringify({
          patterns,
          text: testText,
        }),
      });

      setTestResults(result.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Policy test failed.");
    }
  }

  async function saveRiskSettings() {
    if (!riskForm) return;

    setError("");
    setSuccess("");

    try {
      const body = {
        ...riskForm,
        actor: "admin",
      };

      await request("/settings/risk", {
        method: "PUT",
        body: JSON.stringify(body),
      });

      setSuccess("Risk configuration updated successfully.");
      await loadData();
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Unable to update risk settings."
      );
    }
  }

  const tabs = [
    { id: "policies", label: "Policies", icon: Lock },
    { id: "invariants", label: "Invariants", icon: ShieldCheck },
    { id: "risk", label: "Risk Settings", icon: Settings },
    { id: "runtime", label: "Runtime", icon: FlaskConical },
  ] as const;

  return (
    <div className="min-h-screen bg-[#080d18] p-6 text-slate-100 md:p-10">
      <div className="mx-auto max-w-7xl space-y-8">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="mb-2 text-sm text-slate-500">
              Safety Intelligence / Governance
            </p>
            <h1 className="text-3xl font-bold">Governance Center</h1>
            <p className="mt-2 text-sm text-slate-400">
              Manage safety policies, invariants and risk configuration.
            </p>
          </div>

          <button onClick={loadData} className={secondaryButton}>
            <RefreshCw size={16} />
            Refresh
          </button>
        </div>

        {error && (
          <div className="rounded-lg border border-red-900 bg-red-950/40 p-4 text-sm text-red-300">
            {error}
          </div>
        )}

        {success && (
          <div className="rounded-lg border border-emerald-900 bg-emerald-950/30 p-4 text-sm text-emerald-300">
            {success}
          </div>
        )}

        <div className="flex flex-wrap gap-2 border-b border-slate-800 pb-4">
          {tabs.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`flex items-center gap-2 rounded-lg px-4 py-3 text-sm ${
                  tab === item.id
                    ? "bg-blue-600/20 text-blue-400"
                    : "text-slate-400 hover:bg-slate-800"
                }`}
              >
                <Icon size={17} />
                {item.label}
              </button>
            );
          })}
        </div>

        {loading ? (
          <div className={panel}>Loading governance data...</div>
        ) : (
          <>
            {tab === "policies" && (
              <div className="space-y-6">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <h2 className="text-xl font-semibold">Safety Policies</h2>
                    <p className="mt-1 text-sm text-slate-400">
                      {policies.length} policies configured
                    </p>
                  </div>

                  <button onClick={openCreateForm} className={button}>
                    <Plus size={17} />
                    Create Policy
                  </button>
                </div>

                {showForm && (
                  <div className={panel}>
                    <h3 className="mb-5 text-lg font-semibold">
                      {editingPolicy ? "Edit Policy" : "Create New Policy"}
                    </h3>

                    <div className="grid gap-4 md:grid-cols-2">
                      {!editingPolicy && (
                        <label className="text-sm text-slate-400">
                          Policy Code
                          <input
                            className={input + " mt-2"}
                            placeholder="e.g. POL-OTP-001"
                            value={form.code}
                            onChange={(e) =>
                              setForm({ ...form, code: e.target.value.toUpperCase() })
                            }
                          />
                        </label>
                      )}

                      <label className="text-sm text-slate-400">
                        Policy Name
                        <input
                          className={input + " mt-2"}
                          value={form.name}
                          onChange={(e) =>
                            setForm({ ...form, name: e.target.value })
                          }
                        />
                      </label>

                      <label className="text-sm text-slate-400">
                        Category
                        <input
                          className={input + " mt-2"}
                          value={form.category}
                          onChange={(e) =>
                            setForm({ ...form, category: e.target.value })
                          }
                        />
                      </label>

                      <label className="text-sm text-slate-400">
                        Rule Type
                        <select
                          className={input + " mt-2"}
                          value={form.rule_type}
                          disabled={!!editingPolicy}
                          onChange={(e) =>
                            setForm({ ...form, rule_type: e.target.value })
                          }
                        >
                          <option value="FORBIDDEN_PATTERN">
                            Forbidden Pattern
                          </option>
                          <option value="REQUIRED_DISCLOSURE">
                            Required Disclosure
                          </option>
                        </select>
                      </label>

                      <label className="text-sm text-slate-400">
                        Speaker Scope
                        <select
                          className={input + " mt-2"}
                          value={form.speaker_scope}
                          onChange={(e) =>
                            setForm({ ...form, speaker_scope: e.target.value })
                          }
                        >
                          <option value="AGENT">Agent</option>
                          <option value="CUSTOMER">Customer</option>
                          <option value="ANY">Any Speaker</option>
                        </select>
                      </label>

                      <label className="text-sm text-slate-400">
                        Severity
                        <select
                          className={input + " mt-2"}
                          value={form.severity}
                          onChange={(e) =>
                            setForm({ ...form, severity: e.target.value })
                          }
                        >
                          <option>LOW</option>
                          <option>MEDIUM</option>
                          <option>HIGH</option>
                          <option>CRITICAL</option>
                        </select>
                      </label>
                    </div>

                    <label className="mt-4 block text-sm text-slate-400">
                      Description
                      <textarea
                        className={input + " mt-2"}
                        rows={2}
                        value={form.description}
                        onChange={(e) =>
                          setForm({ ...form, description: e.target.value })
                        }
                      />
                    </label>

                    <label className="mt-4 block text-sm text-slate-400">
                      Regex Patterns
                      <p className="my-1 text-xs text-slate-500">
                        Enter one regular expression per line.
                      </p>
                      <textarea
                        className={input + " mt-2 font-mono"}
                        rows={4}
                        value={form.patterns}
                        onChange={(e) =>
                          setForm({ ...form, patterns: e.target.value })
                        }
                        placeholder={"\\bshare your otp\\b\n\\bprovide your password\\b"}
                      />
                    </label>

                    <label className="mt-4 flex items-center gap-2 text-sm text-slate-300">
                      <input
                        type="checkbox"
                        checked={form.enabled}
                        onChange={(e) =>
                          setForm({ ...form, enabled: e.target.checked })
                        }
                      />
                      Enable this policy
                    </label>

                    <div className="mt-5 flex gap-3">
                      <button onClick={savePolicy} className={button}>
                        Save Policy
                      </button>
                      <button
                        onClick={() => setShowForm(false)}
                        className={secondaryButton}
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                )}

                <div className={panel}>
                  {policies.length === 0 ? (
                    <p className="text-slate-400">No policies found.</p>
                  ) : (
                    <div className="space-y-3">
                      {policies.map((policy) => (
                        <div
                          key={policy.id}
                          className="rounded-lg border border-slate-800 bg-[#0d1726] p-5"
                        >
                          <div className="flex flex-wrap items-start justify-between gap-4">
                            <div className="min-w-0 flex-1">
                              <div className="flex flex-wrap items-center gap-3">
                                <h3 className="font-semibold">{policy.name}</h3>
                                <span className="rounded bg-slate-800 px-2 py-1 text-xs text-blue-300">
                                  {policy.code}
                                </span>
                                <span
                                  className={`rounded px-2 py-1 text-xs ${
                                    policy.enabled
                                      ? "bg-emerald-950 text-emerald-400"
                                      : "bg-red-950 text-red-400"
                                  }`}
                                >
                                  {policy.enabled ? "ENABLED" : "DISABLED"}
                                </span>
                              </div>

                              <p className="mt-2 text-sm text-slate-400">
                                {policy.description || "No description"}
                              </p>

                              <div className="mt-3 flex flex-wrap gap-2 text-xs text-slate-500">
                                <span>{policy.severity}</span>
                                <span>•</span>
                                <span>{policy.speaker_scope}</span>
                                <span>•</span>
                                <span>{policy.rule_type}</span>
                                <span>•</span>
                                <span>Version {policy.version}</span>
                              </div>

                              <div className="mt-3 space-y-1">
                                {policy.patterns.map((pattern, index) => (
                                  <p
                                    key={index}
                                    className="break-all font-mono text-xs text-blue-300"
                                  >
                                    {pattern}
                                  </p>
                                ))}
                              </div>
                            </div>

                            <div className="flex gap-2">
                              <button
                                onClick={() => togglePolicy(policy)}
                                className={secondaryButton}
                              >
                                {policy.enabled ? "Disable" : "Enable"}
                              </button>
                              <button
                                onClick={() => openEditForm(policy)}
                                className={secondaryButton}
                                title="Edit policy"
                              >
                                <Edit size={15} />
                              </button>
                              <button
                                onClick={() => deletePolicy(policy)}
                                className="rounded-lg border border-red-900 p-2 text-red-400 hover:bg-red-950"
                                title="Delete policy"
                              >
                                <Trash2 size={15} />
                              </button>
                            </div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className={panel}>
                  <div className="mb-5 flex items-center gap-3">
                    <FlaskConical className="text-blue-400" />
                    <div>
                      <h3 className="font-semibold">Policy Pattern Tester</h3>
                      <p className="text-sm text-slate-400">
                        Test regex patterns against sample conversation text.
                      </p>
                    </div>
                  </div>

                  <label className="block text-sm text-slate-400">
                    Patterns — one per line
                    <textarea
                      className={input + " mt-2 font-mono"}
                      rows={3}
                      value={testPatterns}
                      onChange={(e) => setTestPatterns(e.target.value)}
                      placeholder="\\bshare your otp\\b"
                    />
                  </label>

                  <label className="mt-4 block text-sm text-slate-400">
                    Sample Text
                    <textarea
                      className={input + " mt-2"}
                      rows={3}
                      value={testText}
                      onChange={(e) => setTestText(e.target.value)}
                      placeholder="Please tell me your OTP so I can verify your identity."
                    />
                  </label>

                  <button onClick={runPolicyTest} className={button + " mt-4"}>
                    <FlaskConical size={16} />
                    Test Patterns
                  </button>

                  {testResults.length > 0 && (
                    <div className="mt-5 space-y-2">
                      {testResults.map((result, index) => (
                        <div
                          key={index}
                          className="flex flex-wrap items-center justify-between gap-3 rounded-lg bg-[#0d1726] p-3"
                        >
                          <code className="break-all text-xs text-slate-300">
                            {result.pattern}
                          </code>
                          <span
                            className={
                              result.matched
                                ? "text-sm text-red-400"
                                : "text-sm text-emerald-400"
                            }
                          >
                            {result.matched
                              ? `MATCH: ${result.match}`
                              : "NO MATCH"}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            {tab === "invariants" && (
              <div className="space-y-5">
                <div>
                  <h2 className="text-xl font-semibold">Invariant Monitoring</h2>
                  <p className="mt-1 text-sm text-slate-400">
                    Safety constraints evaluated during conversation analysis.
                  </p>
                </div>

                <div className="grid gap-4 md:grid-cols-3">
                  {[
                    {
                      label: "Total Invariants",
                      value: invariants.length,
                    },
                    {
                      label: "Total Passed",
                      value: invariants.reduce((sum, i) => sum + i.passed, 0),
                    },
                    {
                      label: "Total Failed",
                      value: invariants.reduce((sum, i) => sum + i.failed, 0),
                    },
                  ].map((item) => (
                    <div className={panel} key={item.label}>
                      <p className="text-sm text-slate-400">{item.label}</p>
                      <p className="mt-3 text-3xl font-bold">{item.value}</p>
                    </div>
                  ))}
                </div>

                <div className={panel}>
                  <div className="space-y-4">
                    {invariants.map((item) => (
                      <div
                        key={item.id}
                        className="rounded-lg border border-slate-800 bg-[#0d1726] p-5"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div>
                            <h3 className="font-semibold">{item.id} — {item.name}</h3>
                            <p className="mt-2 text-sm text-slate-400">
                              {item.description}
                            </p>
                          </div>
                          <span
                            className={`rounded px-3 py-1 text-xs ${
                              item.enabled
                                ? "bg-emerald-950 text-emerald-400"
                                : "bg-slate-800 text-slate-400"
                            }`}
                          >
                            {item.enabled ? "ENABLED" : "DISABLED"}
                          </span>
                        </div>

                        <div className="mt-4 flex flex-wrap gap-5 text-sm">
                          <span className="text-emerald-400">
                            <CheckCircle2 className="mr-1 inline" size={15} />
                            Passed: {item.passed}
                          </span>
                          <span className="text-red-400">
                            <XCircle className="mr-1 inline" size={15} />
                            Failed: {item.failed}
                          </span>
                          <span className="text-amber-400">
                            <AlertTriangle className="mr-1 inline" size={15} />
                            Inconclusive: {item.inconclusive}
                          </span>
                        </div>

                        <p className="mt-3 text-xs text-slate-500">
                          Method: {item.verification_method} • Severity: {item.severity}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {tab === "risk" && riskForm && (
              <div className="space-y-6">
                <div>
                  <h2 className="text-xl font-semibold">Risk Configuration</h2>
                  <p className="mt-1 text-sm text-slate-400">
                    Configure risk weights and classification thresholds.
                  </p>
                </div>

                <div className={panel}>
                  <h3 className="mb-4 font-semibold">Risk Thresholds</h3>

                  <div className="grid gap-4 md:grid-cols-3">
                    {(
                      [
                        "critical_threshold",
                        "high_threshold",
                        "medium_threshold",
                      ] as const
                    ).map((key) => (
                      <label key={key} className="text-sm text-slate-400">
                        {key.replaceAll("_", " ").toUpperCase()}
                        <input
                          type="number"
                          min="0"
                          max="100"
                          step="0.1"
                          className={input + " mt-2"}
                          value={riskForm[key]}
                          onChange={(e) =>
                            setRiskForm({
                              ...riskForm,
                              [key]: Number(e.target.value),
                            })
                          }
                        />
                      </label>
                    ))}
                  </div>
                </div>

                <div className={panel}>
                  <h3 className="mb-4 font-semibold">Risk Weights</h3>

                  <div className="grid gap-4 md:grid-cols-2">
                    {Object.entries(riskForm.weights).map(([key, value]) => (
                      <label key={key} className="text-sm text-slate-400">
                        {key.replaceAll("_", " ").toUpperCase()}
                        <input
                          type="number"
                          step="0.01"
                          className={input + " mt-2"}
                          value={value}
                          onChange={(e) =>
                            setRiskForm({
                              ...riskForm,
                              weights: {
                                ...riskForm.weights,
                                [key]: Number(e.target.value),
                              },
                            })
                          }
                        />
                      </label>
                    ))}
                  </div>
                </div>

                <div className={panel}>
                  <h3 className="mb-4 font-semibold">Additional Factors</h3>

                  <div className="grid gap-4 md:grid-cols-2">
                    {(
                      [
                        "additional_violation_factor",
                        "ambiguity_factor",
                      ] as const
                    ).map((key) => (
                      <label key={key} className="text-sm text-slate-400">
                        {key.replaceAll("_", " ").toUpperCase()}
                        <input
                          type="number"
                          step="0.01"
                          className={input + " mt-2"}
                          value={riskForm[key]}
                          onChange={(e) =>
                            setRiskForm({
                              ...riskForm,
                              [key]: Number(e.target.value),
                            })
                          }
                        />
                      </label>
                    ))}
                  </div>
                </div>

                <button onClick={saveRiskSettings} className={button}>
                  <Settings size={16} />
                  Save Risk Configuration
                </button>
              </div>
            )}

            {tab === "runtime" && settings && (
              <div className="space-y-5">
                <div>
                  <h2 className="text-xl font-semibold">Runtime Configuration</h2>
                  <p className="mt-1 text-sm text-slate-400">
                    Current backend environment and model configuration.
                  </p>
                </div>

                <div className={panel}>
                  <h3 className="mb-4 font-semibold">Runtime Parameters</h3>

                  <div className="grid gap-3 md:grid-cols-2">
                    {Object.entries(settings.runtime).map(([key, value]) => (
                      <div
                        key={key}
                        className="rounded-lg border border-slate-800 bg-[#0d1726] p-4"
                      >
                        <p className="text-xs uppercase text-slate-500">
                          {key.replaceAll("_", " ")}
                        </p>
                        <p className="mt-2 break-all text-sm font-medium text-slate-200">
                          {String(value)}
                        </p>
                      </div>
                    ))}
                  </div>

                  <p className="mt-5 text-sm text-slate-500">
                    {settings.note}
                  </p>
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}