// The SSE client: the browser-side counterpart of the backend's /ask and /summarize streams.
//
// We can't use the browser's EventSource here, because that only does GET and these endpoints
// are POST (the question travels in the body). So we POST with fetch, then read the response
// body as a stream and parse the Server-Sent Events format ourselves.
//
// SSE wire format: events are separated by a blank line. Within an event, lines are
//   event: <name>
//   data: <text>        (there may be several data: lines; rejoin them with "\n")

import { API_URL } from "./api";
import type { Source } from "./types";

export interface StreamHandlers {
  onToken: (text: string) => void; // a piece of the answer
  onSources: (sources: Source[]) => void; // the cited list, once, near the end
  onDone: () => void; // the stream finished cleanly
  onError: (message: string) => void; // the server sent an `error` event, or the request failed
}

interface ParsedEvent {
  event: string;
  data: string;
}

/** Split an accumulated buffer into whole events, leaving any partial event in the buffer. */
function takeEvents(buffer: string): { events: ParsedEvent[]; rest: string } {
  const events: ParsedEvent[] = [];
  let rest = buffer.replace(/\r\n/g, "\n"); // tolerate CRLF
  let gap = rest.indexOf("\n\n");
  while (gap !== -1) {
    events.push(parseEvent(rest.slice(0, gap)));
    rest = rest.slice(gap + 2);
    gap = rest.indexOf("\n\n");
  }
  return { events, rest };
}

function parseEvent(block: string): ParsedEvent {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  }
  return { event, data: data.join("\n") };
}

function dispatch(parsed: ParsedEvent, handlers: StreamHandlers): void {
  switch (parsed.event) {
    case "token":
      handlers.onToken(parsed.data);
      break;
    case "sources":
      handlers.onSources(JSON.parse(parsed.data) as Source[]);
      break;
    case "error":
      handlers.onError((JSON.parse(parsed.data) as { message: string }).message);
      break;
    case "done":
      handlers.onDone();
      break;
  }
}

/**
 * POST `body` to a streaming endpoint and drive `handlers` as events arrive.
 * Pass an AbortSignal to cancel (e.g. the user navigates away or asks again).
 */
export async function streamAnswer(
  path: "/ask" | "/summarize",
  body: Record<string, unknown>,
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") return;
    handlers.onError("Could not reach the server. Is the API running?");
    return;
  }

  if (!response.ok || !response.body) {
    handlers.onError(`The server responded with ${response.status}.`);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const { events, rest } = takeEvents(buffer);
      buffer = rest;
      for (const parsed of events) dispatch(parsed, handlers);
    }
  } catch (err) {
    if ((err as Error).name !== "AbortError") {
      handlers.onError("The connection was interrupted.");
    }
  }
}
