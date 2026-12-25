export interface ModelMessage { role: "system" | "user" | "model"; text: string }

/** A problem worth explaining to the visitor. Never contains the key or Google's raw reply. */
export class DemoError extends Error {}

const ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/";

function explain(status: number, reply: string): string {
  if (status === 401 || status === 403 || reply.includes("API_KEY_INVALID")) {
    return "Google didn’t accept that key. Check that you copied all of it, or create a new one.";
  }
  if (status === 429) return "This key has reached its limit for now. Wait a minute, then try again.";
  if (status >= 500) return "Gemini is busy right now. Please try again in a moment.";
  return "Gemini couldn’t handle that request. Please try again.";
}

/** Send one conversation from the visitor's browser straight to Google, using their own key. */
export async function askGemini(
  model: string, key: string, messages: ModelMessage[], signal: AbortSignal, send: typeof fetch = fetch,
): Promise<string> {
  let response: Response;
  try {
    response = await send(`${ENDPOINT}${encodeURIComponent(model)}:generateContent`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify({
        systemInstruction: { parts: messages.filter((item) => item.role === "system").map(({ text }) => ({ text })) },
        contents: messages.filter((item) => item.role !== "system").map(({ role, text }) => ({ role, parts: [{ text }] })),
      }),
      cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer", signal,
    });
  } catch (failure) {
    if (signal.aborted) throw failure;
    throw new DemoError("Google couldn’t be reached. Check your connection and try again.");
  }
  const body = await response.text();
  if (!response.ok) throw new DemoError(explain(response.status, body));
  let parts: { text?: unknown; thought?: unknown }[];
  try {
    parts = JSON.parse(body).candidates?.[0]?.content?.parts ?? [];
  } catch {
    throw new DemoError("Gemini sent an unreadable reply. Please try again.");
  }
  // An empty reply is left to the agent, which asks for a complete program.
  return parts.filter((part) => typeof part.text === "string" && !part.thought).map((part) => part.text).join("");
}
