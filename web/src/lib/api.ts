// Thin client for the PaperPilot REST endpoints (the SSE endpoints live in ./stream.ts).

import type { Paper, PaperDetail } from "./types";

// The browser talks to the API directly; CORS on the backend allows http://localhost:3000.
export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** Raised for a non-2xx response, carrying the API's human-readable `detail` when present. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function detail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { detail?: string };
    if (body.detail) return body.detail;
  } catch {
    // no JSON body; fall through to a generic message
  }
  return `Request failed (${res.status})`;
}

export async function listPapers(signal?: AbortSignal): Promise<Paper[]> {
  const res = await fetch(`${API_URL}/papers`, { signal });
  if (!res.ok) throw new ApiError(await detail(res), res.status);
  return res.json() as Promise<Paper[]>;
}

export async function getPaper(id: string, signal?: AbortSignal): Promise<PaperDetail> {
  const res = await fetch(`${API_URL}/papers/${id}`, { signal });
  if (!res.ok) throw new ApiError(await detail(res), res.status);
  return res.json() as Promise<PaperDetail>;
}

export async function uploadPaper(file: File): Promise<Paper> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_URL}/papers`, { method: "POST", body: form });
  if (!res.ok) throw new ApiError(await detail(res), res.status);
  return res.json() as Promise<Paper>;
}

export async function deletePaper(id: string): Promise<void> {
  const res = await fetch(`${API_URL}/papers/${id}`, { method: "DELETE" });
  if (!res.ok) throw new ApiError(await detail(res), res.status);
}
