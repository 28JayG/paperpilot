"use client";

// Renders an answer string, turning each [n] citation into a button that opens the source.
// The backend guarantees citations are single-number brackets like [1] or [1][3].

const CITATION = /\[(\d+)\]/g;

interface Props {
  text: string;
  cited: Set<number>; // which numbers appear in the final source list
  activeN: number | null;
  onCite: (n: number) => void;
}

export function AnswerText({ text, cited, activeN, onCite }: Props) {
  const parts: React.ReactNode[] = [];
  let lastIndex = 0;
  let key = 0;

  for (const match of text.matchAll(CITATION)) {
    const n = Number(match[1]);
    const start = match.index ?? 0;
    if (start > lastIndex) parts.push(text.slice(lastIndex, start));

    // Only make it a button if it's a real, cited source; otherwise leave it as plain text.
    if (cited.has(n)) {
      parts.push(
        <button
          key={`cite-${key++}`}
          type="button"
          onClick={() => onCite(n)}
          aria-label={`Show source ${n}`}
          className={`mx-0.5 inline-flex min-w-[1.4em] items-center justify-center rounded px-1 text-xs font-semibold align-baseline focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
            activeN === n
              ? "bg-indigo-600 text-white"
              : "bg-indigo-100 text-indigo-700 hover:bg-indigo-200 dark:bg-indigo-900/50 dark:text-indigo-300"
          }`}
        >
          {n}
        </button>,
      );
    } else {
      parts.push(match[0]);
    }
    lastIndex = start + match[0].length;
  }
  if (lastIndex < text.length) parts.push(text.slice(lastIndex));

  return <p className="whitespace-pre-wrap leading-relaxed">{parts}</p>;
}
