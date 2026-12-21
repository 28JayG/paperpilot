"use client";

import { useEffect, useRef, useState } from "react";
import { streamAnswer } from "@/lib/stream";
import type { Source } from "@/lib/types";
import { AnswerText } from "./AnswerText";
import { SourcePanel } from "./SourcePanel";

type Mode = "ask" | "summarize";

interface Turn {
  id: number;
  prompt: string;
  answer: string;
  sources: Source[];
  error: string | null;
  streaming: boolean;
}

const PLACEHOLDER: Record<Mode, string> = {
  ask: "Ask a question about your papers…",
  summarize: "Enter a topic for a literature summary…",
};

export function ChatClient() {
  const [mode, setMode] = useState<Mode>("ask");
  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [activeN, setActiveN] = useState<number | null>(null);
  const streaming = turns.some((t) => t.streaming);

  const abortRef = useRef<AbortController | null>(null);
  const logEndRef = useRef<HTMLDivElement>(null);
  const nextId = useRef(0);

  useEffect(() => () => abortRef.current?.abort(), []); // cancel on unmount
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ block: "end" });
  }, [turns]);

  function update(id: number, patch: Partial<Turn>) {
    setTurns((prev) => prev.map((t) => (t.id === id ? { ...t, ...patch } : t)));
  }

  function submit() {
    const prompt = input.trim();
    if (!prompt || streaming) return;

    const id = nextId.current++;
    setTurns((prev) => [
      ...prev,
      { id, prompt, answer: "", sources: [], error: null, streaming: true },
    ]);
    setInput("");
    setActiveN(null);

    const controller = new AbortController();
    abortRef.current = controller;

    const path = mode === "ask" ? "/ask" : "/summarize";
    const body = mode === "ask" ? { question: prompt } : { topic: prompt };

    void streamAnswer(
      path,
      body,
      {
        onToken: (text) => setTurns((prev) =>
          prev.map((t) => (t.id === id ? { ...t, answer: t.answer + text } : t)),
        ),
        onSources: (sources) => update(id, { sources }),
        onError: (message) => update(id, { error: message, streaming: false }),
        onDone: () => update(id, { streaming: false }),
      },
      controller.signal,
    );
  }

  return (
    <div className="grid gap-6 lg:grid-cols-[1fr_20rem]">
      <div className="space-y-4">
        {/* Transcript */}
        <div
          role="log"
          aria-live="polite"
          aria-relevant="additions text"
          aria-label="Conversation"
          className="min-h-[16rem] space-y-6"
        >
          {turns.length === 0 && (
            <p className="text-sm text-slate-500">
              Your questions and answers will appear here.
            </p>
          )}
          {turns.map((turn) => {
            const cited = new Set(turn.sources.map((s) => s.n));
            return (
              <div key={turn.id} className="space-y-3">
                <p className="font-medium text-slate-900 dark:text-slate-100">
                  <span className="text-slate-400">
                    {mode === "summarize" ? "Topic: " : "You: "}
                  </span>
                  {turn.prompt}
                </p>
                <div className="rounded-lg border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900">
                  {turn.error ? (
                    <p role="alert" className="text-sm text-red-600 dark:text-red-400">
                      {turn.error}
                    </p>
                  ) : turn.answer ? (
                    <AnswerText
                      text={turn.answer}
                      cited={cited}
                      activeN={activeN}
                      onCite={setActiveN}
                    />
                  ) : (
                    <p className="text-sm text-slate-400">
                      <span className="inline-block animate-pulse">Thinking…</span>
                    </p>
                  )}
                </div>
                <div className="lg:hidden">
                  <SourcePanel sources={turn.sources} activeN={activeN} />
                </div>
              </div>
            );
          })}
          <div ref={logEndRef} />
        </div>

        {/* Composer */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submit();
          }}
          className="sticky bottom-4 space-y-2 rounded-lg border border-slate-200 bg-white p-3 shadow-sm dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex gap-1" role="group" aria-label="Answer mode">
            {(["ask", "summarize"] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setMode(m)}
                aria-pressed={mode === m}
                className={`rounded px-2.5 py-1 text-xs font-medium ${
                  mode === m
                    ? "bg-indigo-600 text-white"
                    : "text-slate-500 hover:bg-slate-100 dark:hover:bg-slate-800"
                }`}
              >
                {m === "ask" ? "Ask" : "Summarize"}
              </button>
            ))}
          </div>
          <div className="flex items-end gap-2">
            <label htmlFor="prompt" className="sr-only">
              {PLACEHOLDER[mode]}
            </label>
            <textarea
              id="prompt"
              rows={2}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                }
              }}
              placeholder={PLACEHOLDER[mode]}
              disabled={streaming}
              className="flex-1 resize-none rounded-md border border-slate-300 bg-transparent px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 disabled:opacity-60 dark:border-slate-700"
            />
            <button
              type="submit"
              disabled={streaming || !input.trim()}
              className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 disabled:opacity-50"
            >
              {streaming ? "…" : "Send"}
            </button>
          </div>
          <p className="text-xs text-slate-400">Enter to send · Shift+Enter for a new line</p>
        </form>
      </div>

      {/* Sources: a sticky side column on wide screens (the latest turn's sources). */}
      <div className="hidden lg:block">
        <div className="sticky top-6">
          <SourcePanel
            sources={turns[turns.length - 1]?.sources ?? []}
            activeN={activeN}
          />
        </div>
      </div>
    </div>
  );
}
