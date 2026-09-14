const configuredApiBaseUrl = process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "");

// A static export is served by the same public origin as the API in production.
// Keep the explicit environment variable for local split frontend/backend setups,
// but never send production visitors to their own localhost when it is omitted.
export const API_BASE_URL =
  configuredApiBaseUrl ||
  (typeof window === "undefined" || window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1"
    ? "http://localhost:8000"
    : window.location.origin);

export type JobOptions = {
  submission_mode: "predict" | "annotated";
  run_prokka: boolean;
  run_six_frame: boolean;
  both_strands?: boolean;
  top_k: number;
};

export type JobStatus = {
  job_id: string;
  status: "queued" | "running" | "done" | "failed" | "expired";
  progress: number | null;
  stage: string;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  expires_at: string;
};

export type Peak = {
  rank: number;
  pos: number;
  /** Combined per-position score in the current adapter; older annotation payloads may use a sentinel. */
  prob?: number | null;
  no_PRF_prob?: number | null;
  minus1_PRF_prob?: number | null;
  plus1_PRF_prob?: number | null;
  type?: -1 | 0 | 1 | null;
  source?: "model" | "gff_ribosomal_slippage" | string;
};

export type RecordResult = {
  accession_id: string;
  length: number;
  strand?: "+" | "-";
  /** Interpret only with sequence_prob_kind; an unmarked saved response is ambiguous. */
  sequence_prob?: number | null;
  sequence_prob_kind?: "max_per_position_prf" | "legacy_sequence_probability" | "unknown" | string;
  /** Orientation of the model tracks; annotation calls can select a different strand. */
  probability_strand?: "+" | "-" | null;
  top_peaks: Peak[];
  tracks_url: string;
  sequence_url: string;
  annotations: {
    annotation_url: string;
    six_frame_url: string;
  };
};

export type JobWarning = {
  code: string;
  message: string;
};

export type ResultsPayload = {
  job_id: string;
  options: JobOptions;
  records: RecordResult[];
  downloads: Record<string, string>;
  warnings?: JobWarning[];
};

export function apiUrl(pathOrUrl: string): string {
  if (/^https?:\/\//i.test(pathOrUrl)) {
    return pathOrUrl;
  }
  return `${API_BASE_URL}${pathOrUrl.startsWith("/") ? pathOrUrl : `/${pathOrUrl}`}`;
}

export async function apiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(apiUrl(path), init);
  const text = await response.text();
  const payload = text ? JSON.parse(text) : {};
  if (!response.ok) {
    throw new Error(payload.detail || "Backend request failed.");
  }
  return payload as T;
}
