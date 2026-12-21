import { LibraryClient } from "@/components/LibraryClient";

// Server component shell. The library itself is interactive (upload, status polling),
// so the data fetching lives in the client island below.
export default function LibraryPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Library</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Upload research papers (PDF). Each one is split, embedded and indexed so you can ask
          questions across all of them.
        </p>
      </div>
      <LibraryClient />
    </div>
  );
}
