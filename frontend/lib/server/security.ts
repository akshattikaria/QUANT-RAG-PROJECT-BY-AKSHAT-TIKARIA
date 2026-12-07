import { createHash, timingSafeEqual } from "node:crypto";

export type WorkspaceAccess = "allowed" | "unauthorized" | "unconfigured";

/** Hash both operands so comparisons take the same time regardless of length. */
function equalCredential(actual: string, expected: string): boolean {
  return timingSafeEqual(
    createHash("sha256").update(actual).digest(),
    createHash("sha256").update(expected).digest(),
  );
}

/** Production access is closed until both workspace credentials are configured. */
export function authorizeWorkspace(
  authorization: string | null,
  environment: NodeJS.ProcessEnv = process.env,
): WorkspaceAccess {
  const username = environment.FRONTEND_USERNAME ?? "";
  const password = environment.FRONTEND_PASSWORD ?? "";
  if (!username && !password && environment.NODE_ENV === "development") {
    return "allowed";
  }
  if (
    !username.trim() ||
    username.includes(":") ||
    username.length > 100 ||
    password.length < 16 ||
    password.length > 256
  ) {
    return "unconfigured";
  }
  if (!authorization || authorization.length > 4096) return "unauthorized";
  const encoded = /^Basic ([A-Za-z0-9+/]+={0,2})$/i.exec(authorization)?.[1];
  if (!encoded) return "unauthorized";
  const credentials = Buffer.from(encoded, "base64").toString("utf8");
  const separator = credentials.indexOf(":");
  if (separator < 0) return "unauthorized";
  const validUsername = equalCredential(credentials.slice(0, separator), username);
  const validPassword = equalCredential(credentials.slice(separator + 1), password);
  return validUsername && validPassword ? "allowed" : "unauthorized";
}

/** Reject ambient-cookie/Basic-auth requests coming from another website. */
export function isSameOrigin(request: Request): boolean {
  const origin = request.headers.get("origin");
  if (!origin || request.headers.get("sec-fetch-site") === "cross-site") return false;
  try {
    const requestUrl = new URL(request.url);
    if (requestUrl.protocol !== "http:" && requestUrl.protocol !== "https:") return false;
    const host = request.headers.get("host");
    // Next can construct request.url from its bind address (e.g. 0.0.0.0).
    // The browser-controlled destination is the HTTP Host authority instead;
    // browser JavaScript cannot override it. Never accept forwarded authorities.
    if (host === null) return origin === requestUrl.origin;
    if (!host || /[\s,/@\\?#]/.test(host)) return false;
    const destination = new URL(`${requestUrl.protocol}//${host}`);
    return Boolean(destination.hostname) && origin === destination.origin;
  } catch {
    return false;
  }
}

export class BodyLimitError extends Error {
  constructor() {
    super("Body exceeded its configured limit");
    this.name = "BodyLimitError";
  }
}

/** Bound streamed bodies as well as declared lengths; never buffer without a cap. */
export async function readBoundedBytes(
  source: Request | Response,
  maximumBytes: number,
): Promise<Uint8Array<ArrayBuffer>> {
  const declaredLength = source.headers.get("content-length");
  if (declaredLength && /^\d+$/.test(declaredLength) && Number(declaredLength) > maximumBytes) {
    await source.body?.cancel();
    throw new BodyLimitError();
  }
  if (!source.body) throw new SyntaxError("Expected a request body");
  const reader = source.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const chunk = await reader.read();
      if (chunk.done) break;
      total += chunk.value.byteLength;
      if (total > maximumBytes) {
        await reader.cancel();
        throw new BodyLimitError();
      }
      chunks.push(chunk.value);
    }
  } finally {
    reader.releaseLock();
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

/** Decode JSON only after its entire body has passed the byte limit. */
export async function readBoundedJson(
  source: Request | Response,
  maximumBytes: number,
): Promise<unknown> {
  const bytes = await readBoundedBytes(source, maximumBytes);
  return JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes));
}

/** The browser can submit a question, never execution parameters or Python code. */
export function parseQueryBody(value: unknown): string {
  if (
    typeof value !== "object" ||
    value === null ||
    Array.isArray(value) ||
    Object.keys(value).length !== 1 ||
    !("query" in value) ||
    typeof value.query !== "string"
  ) {
    throw new TypeError("Provide only a query string");
  }
  const query = value.query.trim();
  if (!query || query.length > 8000) {
    throw new TypeError("The query must contain between 1 and 8000 characters");
  }
  return query;
}
