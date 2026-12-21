"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { ApiError, deletePaper, listPapers, uploadPaper } from "@/lib/api";
import type { Paper } from "@/lib/types";
import { StatusBadge } from "./StatusBadge";
import { UploadDropzone } from "./UploadDropzone";

const POLL_MS = 2000;

function isBusy(papers: Paper[]): boolean {
  return papers.some((p) => p.status === "pending" || p.status === "processing");
}

export function LibraryClient() {
  const [papers, setPapers] = useState<Paper[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      setPapers(await listPapers(signal));
      setError(null);
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      setError(err instanceof ApiError ? err.message : "Could not reach the API.");
    } finally {
      setLoading(false);
    }
  }, []);

  // Initial load.
  useEffect(() => {
    const controller = new AbortController();
    // refresh() only setStates after an async fetch resolves, not synchronously here.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void refresh(controller.signal);
    return () => controller.abort();
  }, [refresh]);

  // Poll while any paper is still being processed, then stop.
  const busy = isBusy(papers);
  useEffect(() => {
    if (!busy) return;
    const id = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(id);
  }, [busy, refresh]);

  const handleFiles = useCallback(
    async (files: FileList) => {
      setUploading(true);
      setError(null);
      try {
        for (const file of Array.from(files)) {
          await uploadPaper(file);
        }
        await refresh();
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Upload failed.");
      } finally {
        setUploading(false);
      }
    },
    [refresh],
  );

  const handleDelete = useCallback(
    async (paper: Paper) => {
      if (!window.confirm(`Remove "${paper.title}" and its chunks?`)) return;
      try {
        await deletePaper(paper.id);
        await refresh();
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Delete failed.");
      }
    },
    [refresh],
  );

  return (
    <div className="space-y-6">
      <UploadDropzone onFiles={handleFiles} uploading={uploading} />

      {error && (
        <p
          role="alert"
          className="rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900 dark:bg-red-950/50 dark:text-red-300"
        >
          {error}
        </p>
      )}

      <section aria-labelledby="papers-heading" className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 id="papers-heading" className="text-lg font-semibold">
            Papers {papers.length > 0 && <span className="text-slate-400">({papers.length})</span>}
          </h2>
          {papers.some((p) => p.status === "ready") && (
            <Link
              href="/chat"
              className="text-sm font-medium text-indigo-600 hover:underline dark:text-indigo-400"
            >
              Ask a question →
            </Link>
          )}
        </div>

        {loading ? (
          <p className="text-sm text-slate-500">Loading…</p>
        ) : papers.length === 0 ? (
          <p className="rounded-md border border-dashed border-slate-300 px-4 py-8 text-center text-sm text-slate-500 dark:border-slate-700">
            No papers yet. Upload a PDF to get started.
          </p>
        ) : (
          <ul className="divide-y divide-slate-200 overflow-hidden rounded-lg border border-slate-200 bg-white dark:divide-slate-800 dark:border-slate-800 dark:bg-slate-900">
            {papers.map((paper) => (
              <li key={paper.id} className="flex items-center gap-4 px-4 py-3">
                <div className="min-w-0 flex-1">
                  <p className="truncate font-medium">{paper.title}</p>
                  <p className="truncate text-xs text-slate-500">
                    {paper.filename}
                    {paper.page_count != null && ` · ${paper.page_count} pages`}
                  </p>
                  {paper.status === "failed" && paper.error && (
                    <p className="mt-1 text-xs text-red-600 dark:text-red-400">{paper.error}</p>
                  )}
                </div>
                <StatusBadge status={paper.status} />
                <button
                  type="button"
                  onClick={() => void handleDelete(paper)}
                  className="rounded p-1.5 text-slate-400 hover:bg-slate-100 hover:text-red-600 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 dark:hover:bg-slate-800"
                  aria-label={`Remove ${paper.title}`}
                >
                  <svg
                    aria-hidden
                    viewBox="0 0 20 20"
                    fill="currentColor"
                    className="h-4 w-4"
                  >
                    <path
                      fillRule="evenodd"
                      d="M8.75 1a1 1 0 0 0-.95.68L7.3 3H4a1 1 0 0 0 0 2h12a1 1 0 1 0 0-2h-3.3l-.5-1.32A1 1 0 0 0 11.25 1h-2.5ZM5 7a1 1 0 0 1 1 1v7a1 1 0 1 0 2 0V8a1 1 0 1 1 2 0v7a1 1 0 1 0 2 0V8a1 1 0 1 1 2 0v7a3 3 0 0 1-3 3H8a3 3 0 0 1-3-3V7Z"
                      clipRule="evenodd"
                    />
                  </svg>
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
