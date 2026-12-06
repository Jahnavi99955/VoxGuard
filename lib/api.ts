export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000/api/v1"
).replace(/\/$/, "");

// ---------------- DASHBOARD ----------------

export interface DashboardOverview {
  window_days: number;
  total_conversations: number;
  safety_status: Record<string, number>;
  risk_levels: Record<string, number>;
  open_alerts: Record<string, number>;
  open_alerts_total: number;
  violations_by_category: Record<string, number>;
  violations_by_method: {
    deterministic: number;
    probabilistic: number;
  };
  avg_risk_score: number;
  trend: Array<Record<string, string | number>>;
  unsafe_rate: number;
  demo_conversations: number;
}

// ---------------- CONVERSATIONS ----------------

export interface Conversation {
  id: string;
  external_id: string | null;
  source: string;
  channel: string;
  agent_id: string | null;
  status: string;
  safety_status: string;
  risk_score: number;
  risk_level: string | null;
  analysis_version: number;
  is_demo: boolean;
  created_at: string;
  analyzed_at: string | null;
}

export interface ConversationMessage {
  id: string;
  seq: number;
  speaker: string;
  speaker_source: string;
  speaker_confidence?: number | null;
  original_speaker: string | null;
  text: string;
  redaction_count: number;
  start_s: number | null;
  end_s: number | null;
}

export interface ConversationDetail extends Conversation {
  customer_ref: string | null;
  analysis_error: string | null;
  analysis_meta: Record<string, unknown>;
  messages: ConversationMessage[];
  violations: Array<Record<string, unknown>>;
  invariant_results: Array<Record<string, unknown>>;
  risk: Record<string, unknown> | null;
  alerts: Alert[];
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

// ---------------- ALERTS ----------------

export interface Alert {
  id: string;
  conversation_id: string;
  violation_id: string | null;
  analysis_version: number;
  category: string;
  severity: string;
  risk_score: number;
  evidence: string;
  deterministic: boolean;
  status: string;
  is_demo: boolean;
  created_at: string;
  updated_at: string;
}

export interface AlertReview {
  id: string;
  alert_id: string;
  conversation_id: string;
  reviewer: string;
  action: string;
  notes: string;
  previous_status: string;
  new_status: string;
  created_at: string;
}

export interface AlertDetail extends Alert {
  reviews: AlertReview[];
}

export type ReviewAction =
  | "ACKNOWLEDGE"
  | "ESCALATE"
  | "CONFIRM"
  | "FALSE_POSITIVE"
  | "RESOLVE"
  | "REOPEN";

// ---------------- COMMON API FUNCTION ----------------

async function apiFetch<T>(
  path: string,
  options?: RequestInit
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    cache: "no-store",
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...options?.headers,
    },
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => null);

    throw new Error(
      errorData?.detail ||
        `API request failed: ${response.status}`
    );
  }

  return response.json();
}

// ---------------- DASHBOARD API ----------------

export async function getDashboardOverview(): Promise<DashboardOverview> {
  return apiFetch<DashboardOverview>(
    "/dashboard/overview?days=30"
  );
}

// ---------------- CONVERSATION API ----------------

export async function getConversations(
  page = 1,
  pageSize = 25,
  safetyStatus?: string
): Promise<PaginatedResponse<Conversation>> {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });

  if (safetyStatus && safetyStatus !== "ALL") {
    params.set("safety_status", safetyStatus);
  }

  return apiFetch<PaginatedResponse<Conversation>>(
    `/conversations?${params.toString()}`
  );
}

export async function getConversation(
  conversationId: string
): Promise<ConversationDetail> {
  return apiFetch<ConversationDetail>(
    `/conversations/${encodeURIComponent(conversationId)}`
  );
}

// ---------------- ALERT API ----------------

export async function getAlerts(
  page = 1,
  pageSize = 25,
  status?: string,
  severity?: string
): Promise<PaginatedResponse<Alert>> {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });

  if (status && status !== "ALL") {
    params.set("status", status);
  }

  if (severity && severity !== "ALL") {
    params.set("severity", severity);
  }

  return apiFetch<PaginatedResponse<Alert>>(
    `/alerts?${params.toString()}`
  );
}

export async function getAlert(
  alertId: string
): Promise<AlertDetail> {
  return apiFetch<AlertDetail>(
    `/alerts/${encodeURIComponent(alertId)}`
  );
}

export async function reviewAlert(
  alertId: string,
  action: ReviewAction,
  reviewer: string,
  notes: string
): Promise<AlertReview> {
  return apiFetch<AlertReview>(
    `/alerts/${encodeURIComponent(alertId)}/review`,
    {
      method: "POST",
      body: JSON.stringify({
        action,
        reviewer,
        notes,
      }),
    }
  );
}

export type SpeakerStrategy =
  | "DIARIZATION"
  | "UNKNOWN"
  | "ALTERNATING_AGENT_FIRST"
  | "ALTERNATING_CUSTOMER_FIRST";

export type SpeakerLabel = "AGENT" | "CUSTOMER" | "UNKNOWN";

export interface TranscriptionSegment {
  start_s: number | null;
  end_s: number | null;
  text: string;
  speaker?: string;
  speaker_confidence?: number | null;
  speaker_source?: string;
  overlapping_speakers?: boolean;
}

export interface AudioTranscription {
  id: string;
  status: string;
  engine: string;
  model_name: string;
  language: string | null;
  language_probability: number | null;
  attempts: number;
  duration_ms: number | null;
  error: string | null;
  diarization_status?: string | null;
  diarization_error?: string | null;
  diarization_speakers?: number | null;
  segments: TranscriptionSegment[];
  conversation_id: string | null;
  created_at: string;
}

export interface AudioRecording {
  id: string;
  conversation_id: string | null;
  filename: string;
  content_type: string;
  format: string;
  size_bytes: number;
  duration_s: number | null;
  speaker_strategy: SpeakerStrategy | string;
  status: string;
  error: string | null;
  is_demo: boolean;
  created_at: string;
  transcriptions: AudioTranscription[];
}

export interface AudioPipelineStatus {
  ffmpeg: boolean;
  ffprobe: boolean;
  faster_whisper_installed: boolean;
  configured_model: string;
  device: string;
  compute_type: string;
  model_cache_dir: string;
  models_on_disk: string[];
  models_loaded: string[];
  speaker_strategies: SpeakerStrategy[];
  diarization_available?: boolean;
  diarization_backend?: string;
  diarization_models_on_disk?: string[];
  diarization_requires_auth?: boolean;
  diarization: string;
}

export async function correctConversationSpeaker(
  conversationId: string,
  seq: number,
  speaker: SpeakerLabel,
  reviewer = "reviewer",
  reanalyze = true
): Promise<ConversationDetail> {
  return apiFetch<ConversationDetail>(
    `/conversations/${encodeURIComponent(conversationId)}/speakers`,
    {
      method: "POST",
      body: JSON.stringify({
        seq,
        speaker,
        reviewer,
        reanalyze,
      }),
    }
  );
}

// ---------------- AUDIO API ----------------

export async function getAudioStatus(): Promise<AudioPipelineStatus> {
  return apiFetch<AudioPipelineStatus>("/audio/status");
}

export async function getAudioRecordings(
  page = 1,
  pageSize = 25,
  status?: string
): Promise<PaginatedResponse<AudioRecording>> {
  const params = new URLSearchParams({
    page: String(page),
    page_size: String(pageSize),
  });
  if (status && status !== "ALL") {
    params.set("status", status);
  }
  return apiFetch<PaginatedResponse<AudioRecording>>(
    `/audio?${params.toString()}`
  );
}

export async function getAudioRecording(
  audioId: string
): Promise<AudioRecording> {
  return apiFetch<AudioRecording>(
    `/audio/${encodeURIComponent(audioId)}`
  );
}

export function uploadAudioFile(
  file: File,
  speakerStrategy: SpeakerStrategy,
  onProgress?: (percent: number) => void
): Promise<AudioRecording> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file);
    form.append("speaker_strategy", speakerStrategy);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE_URL}/audio`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) {
        onProgress(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      let parsed: unknown = null;
      try {
        parsed = JSON.parse(xhr.responseText);
      } catch {
        parsed = null;
      }

      if (xhr.status >= 200 && xhr.status < 300 && parsed) {
        resolve(parsed as AudioRecording);
        return;
      }

      const detail =
        parsed &&
        typeof parsed === "object" &&
        "detail" in parsed &&
        typeof (parsed as { detail?: unknown }).detail === "string"
          ? (parsed as { detail: string }).detail
          : `Audio upload failed (${xhr.status})`;
      reject(new Error(detail));
    };

    xhr.onerror = () => {
      reject(new Error("Network error while uploading audio file."));
    };

    xhr.send(form);
  });
}

export async function retryAudioTranscription(
  audioId: string,
  wait = false
): Promise<AudioRecording> {
  const params = new URLSearchParams();
  if (wait) {
    params.set("wait", "true");
  }
  const qs = params.toString();
  return apiFetch<AudioRecording>(
    `/audio/${encodeURIComponent(audioId)}/retry${qs ? `?${qs}` : ""}`,
    { method: "POST" }
  );
}