// Shapes returned by the PaperPilot API. Kept in sync with backend/app/schemas.py by hand.

export type PaperStatus = "pending" | "processing" | "ready" | "failed";

export interface Paper {
  id: string;
  title: string;
  filename: string;
  status: PaperStatus;
  error: string | null;
  page_count: number | null;
  created_at: string;
  updated_at: string;
}

export interface PaperDetail extends Paper {
  chunk_count: number;
}

// One entry of the `sources` event the /ask and /summarize streams end with.
export interface Source {
  n: number; // the [n] used in the answer
  paper: string;
  pages: string; // "4" or "4-5"
  snippet: string;
}
