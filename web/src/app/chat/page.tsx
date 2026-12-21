import { ChatClient } from "@/components/ChatClient";

export default function ChatPage() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Chat</h1>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Ask a question or request a literature summary. Answers cite the papers they draw from;
          click a citation to see the source.
        </p>
      </div>
      <ChatClient />
    </div>
  );
}
