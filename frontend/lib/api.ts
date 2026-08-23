export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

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
  prob: number | null;
  type: -1 | 0 | 1;
  flank_minus1: number | null;
  flank_plus1: number | null;
  source?: "model" | "gff_ribosomal_slippage" | string;
};

export type RecordResult = {
  accession_id: string;
  length: number;
  strand?: "+" | "-";
  sequence_prob: number | null;
  top_peaks: Peak[];
  tracks_url: string;
  sequence_url: string;
  annotations: {
    annotation_url: string;
    six_frame_url: string;
  };
};

export type ResultsPayload = {
  job_id: string;
  options: JobOptions;
  records: RecordResult[];
  downloads: Record<string, string>;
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
