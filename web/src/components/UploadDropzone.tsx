"use client";

import { useRef, useState } from "react";

interface Props {
  onFiles: (files: FileList) => void;
  uploading: boolean;
}

export function UploadDropzone({ onFiles, uploading }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        if (e.dataTransfer.files.length) onFiles(e.dataTransfer.files);
      }}
      className={`rounded-lg border-2 border-dashed px-6 py-8 text-center transition-colors ${
        dragging
          ? "border-indigo-500 bg-indigo-50 dark:bg-indigo-950/30"
          : "border-slate-300 dark:border-slate-700"
      }`}
    >
      <input
        ref={inputRef}
        type="file"
        accept="application/pdf"
        multiple
        className="sr-only"
        onChange={(e) => {
          if (e.target.files?.length) onFiles(e.target.files);
          e.target.value = ""; // allow re-selecting the same file
        }}
      />
      <p className="text-sm text-slate-600 dark:text-slate-400">
        Drag a PDF here, or{" "}
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={uploading}
          className="font-medium text-indigo-600 underline underline-offset-2 hover:text-indigo-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 disabled:opacity-50 dark:text-indigo-400"
        >
          browse
        </button>
      </p>
      <p className="mt-1 text-xs text-slate-400" aria-live="polite">
        {uploading ? "Uploading…" : "PDF only"}
      </p>
    </div>
  );
}
