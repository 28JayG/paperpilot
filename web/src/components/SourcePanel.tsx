"use client";

import { useEffect, useRef } from "react";
import type { Source } from "@/lib/types";

interface Props {
  sources: Source[];
  activeN: number | null;
}

export function SourcePanel({ sources, activeN }: Props) {
  const activeRef = useRef<HTMLLIElement>(null);

  // When a citation is clicked, bring its source into view.
  useEffect(() => {
    if (activeN != null) activeRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [activeN]);

  if (sources.length === 0) return null;

  return (
    <aside
      aria-label="Cited sources"
      className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900"
    >
      <h3 className="mb-3 text-sm font-semibold text-slate-700 dark:text-slate-300">Sources</h3>
      <ol className="space-y-3">
        {sources.map((source) => {
          const active = source.n === activeN;
          return (
            <li
              key={source.n}
              ref={active ? activeRef : null}
              className={`rounded-md border p-3 text-sm transition-colors ${
                active
                  ? "border-indigo-400 bg-indigo-50 dark:border-indigo-600 dark:bg-indigo-950/40"
                  : "border-slate-200 dark:border-slate-800"
              }`}
            >
              <div className="flex items-baseline gap-2">
                <span className="inline-flex h-5 min-w-[1.25rem] items-center justify-center rounded bg-indigo-600 px-1 text-xs font-semibold text-white">
                  {source.n}
                </span>
                <span className="font-medium">{source.paper}</span>
                <span className="text-xs text-slate-500">p. {source.pages}</span>
              </div>
              <p className="mt-2 text-slate-600 dark:text-slate-400">
                <q>{source.snippet}</q>
              </p>
            </li>
          );
        })}
      </ol>
    </aside>
  );
}
