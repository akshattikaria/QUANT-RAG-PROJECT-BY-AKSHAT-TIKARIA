import "server-only";

import { createHash, randomUUID } from "node:crypto";

import { parseAnalysisResult, parseDatasets, parseDeclineReason, parseFailureReviews, parseUploadRejection, parseUploadResult, type ReviewRecord } from "@/lib/contracts";
import { authorizeWorkspace, BodyLimitError, readBoundedJson } from "@/lib/server/security";

const RESPONSE_LIMIT = 2 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = 250_000;

type GatewayError = {
  error: { code: string; message: string; request_id: string };
  reviews?: ReviewRecord[];
};

/** Never return environment variables, upstream exception text, or auth headers. */
export function errorResponse(
  code: string,
  message: string,
  status: number,
  requestId?: string | null,
  reviews?: ReviewRecord[],
): Response {
  const correlation = requestId && /^(?:[a-f0-9]{32}|[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12})$/i.test(requestId)
    ? requestId
    : randomUUID();
  return Response.json(
    { error: { code, message, request_id: correlation }, ...(reviews === undefined ? {} : { reviews }) } satisfies GatewayError,
    { status, headers: { "Cache-Control": "no-store", "X-Request-ID": correlation } },
  );
}

/** Check access before reading a body, even if this route bypasses Next proxy. */
export function workspaceDenial(request: Request): Response | null {
  const access = authorizeWorkspace(request.headers.get("authorization"));
  if (access === "allowed") return null;
  const response = errorResponse(
    access === "unconfigured" ? "workspace_unconfigured" : "authentication_required",
    access === "unconfigured" ? "Configure workspace access before using this service." : "Workspace sign-in is required.",
    access === "unconfigured" ? 503 : 401,
  );
  if (access === "unauthorized") {
    response.headers.set("WWW-Authenticate", 'Basic realm="Quant-RAG workspace", charset="UTF-8"');
  }
  return response;
}

function settings(): { base: URL; token: string } | null {
  const token = process.env.API_TOKEN?.trim() ?? "";
  if (!/^[A-Za-z0-9._~-]{32,512}$/.test(token)) return null;
  try {
    const base = new URL(process.env.API_BASE_URL?.trim() || "http://127.0.0.1:9000");
    const local = ["127.0.0.1", "localhost", "[::1]"].includes(base.hostname);
    if (
      base.username ||
      base.password ||
      base.search ||
      base.hash ||
      (base.protocol !== "https:" && !(local && base.protocol === "http:"))
    ) {
      return null;
    }
    return { base, token };
  } catch {
    return null;
  }
}

function upstreamFailure(status: number, requestId: string | null, upload: boolean, reviews?: ReviewRecord[]): Response {
  if (upload && status === 413) {
    return errorResponse("upload_limit", "The file exceeds an upload or workspace storage limit. Try a smaller file or contact the workspace owner.", 413, requestId);
  }
  if (upload && status === 409) {
    return errorResponse("upload_conflict", "Another file is being prepared. Please try this upload again shortly.", 409, requestId);
  }
  if (status === 429) {
    const response = errorResponse(
      "busy",
      "The analysis service is handling another request. Please try again shortly.",
      429,
      requestId,
    );
    response.headers.set("Retry-After", "5");
    return response;
  }
  if (status === 400 || status === 422) {
    return errorResponse(
      upload ? "invalid_upload" : "analysis_failed",
      upload
        ? "This file could not be prepared. Use a CSV or Excel file with column headers and numeric data and check its size and layout."
        : "The analysis could not produce a valid result. Refine the question or check the available datasets.",
      422,
      requestId,
      reviews,
    );
  }
  if (status === 504) {
    return errorResponse(
      upload ? "upload_timeout" : "analysis_timeout",
      upload
        ? "Preparing the file reached its time limit. Refresh the available files before retrying; preparation may still be finishing."
        : "The analysis reached its time limit. Try a smaller question after the service finishes cleanup.",
      504,
      requestId,
    );
  }
  if (status === 401 || status === 403 || status === 503) {
    return errorResponse(
      "service_unavailable",
      "The analysis service is not ready. Check its credentials, data, index, and execution backend.",
      503,
      requestId,
    );
  }
  return errorResponse("upstream_error", "The analysis service could not complete this request.", 502, requestId);
}

/** Relay a fixed operation, preserving cancellation and a bounded timeout/body. */
export async function forwardRequest(
  operation: "datasets" | "analyze" | "uploads",
  request: Request,
  input?: string | FormData,
): Promise<Response> {
  // Keep the relay protected even if a future routing change bypasses proxy.ts.
  const denial = workspaceDenial(request);
  if (denial) return denial;
  const configuration = settings();
  if (!configuration) {
    return errorResponse(
      "service_unconfigured",
      "Connect the workspace to an analysis service using its server-side configuration.",
      503,
    );
  }
  const timeout = AbortSignal.timeout(operation === "datasets" ? 15_000 : REQUEST_TIMEOUT_MS);
  const signal = AbortSignal.any([request.signal, timeout]);
  const base = configuration.base.toString().replace(/\/$/, "");
  const path = operation === "analyze" ? "/v1/queries" : operation === "uploads" ? "/v1/uploads" : "/v1/datasets";
  try {
    const response = await fetch(`${base}${path}`, {
      method: operation === "datasets" ? "GET" : "POST",
      headers: {
        Authorization: `Bearer ${configuration.token}`,
        Accept: "application/json",
        ...(operation === "analyze" ? { "Content-Type": "application/json" } : {}),
      },
      ...(operation === "analyze" ? { body: JSON.stringify({ query: input }) } : {}),
      // Fetch generates its own multipart boundary. Never forward the incoming
      // browser boundary or browser credentials to the backend.
      ...(operation === "uploads" && input instanceof FormData ? { body: input } : {}),
      cache: "no-store",
      redirect: "error",
      signal,
    });
    if (!response.ok) {
      if (operation === "analyze" && response.status === 422) {
        const contentType = response.headers.get("content-type") ?? "";
        if (!/^application\/json(?:\s*;|$)/i.test(contentType)) {
          await response.body?.cancel();
          return errorResponse("invalid_response", "The analysis service returned an invalid response.", 502);
        }
        const value = await readBoundedJson(response, RESPONSE_LIMIT);
        try {
          const reviews = parseFailureReviews(value);
          const reason = parseDeclineReason(value);
          const requestId = response.headers.get("x-request-id");
          return reason === null
            ? upstreamFailure(422, requestId, false, reviews)
            : errorResponse("analysis_declined", reason, 422, requestId, reviews);
        } catch {
          return errorResponse("invalid_response", "The analysis service returned an invalid review history.", 502);
        }
      }
      if (operation === "uploads" && response.status === 422 &&
          /^application\/json(?:\s*;|$)/i.test(response.headers.get("content-type") ?? "")) {
        const reason = parseUploadRejection(await readBoundedJson(response, RESPONSE_LIMIT));
        if (reason) return errorResponse("invalid_upload", reason, 422, response.headers.get("x-request-id"));
      } else {
        await response.body?.cancel();
      }
      return upstreamFailure(response.status, response.headers.get("x-request-id"), operation === "uploads");
    }
    const contentType = response.headers.get("content-type") ?? "";
    if (!/^application\/json(?:\s*;|$)/i.test(contentType)) {
      await response.body?.cancel();
      return errorResponse("invalid_response", "The analysis service returned an invalid response.", 502);
    }
    const value = await readBoundedJson(response, RESPONSE_LIMIT);
    try {
      const parsed = operation === "analyze" ? parseAnalysisResult(value) : operation === "uploads" ? parseUploadResult(value) : parseDatasets(value);
      if ("reviews" in parsed && parsed.reviews.length > 0 && parsed.reviews.at(-1)?.code_sha256 !== createHash("sha256").update(parsed.code).digest("hex")) {
        return errorResponse("invalid_response", "The analysis service returned an inconsistent code review.", 502);
      }
      return Response.json(parsed, {
        status: operation === "uploads" ? 201 : 200,
        headers: { "Cache-Control": "no-store" },
      });
    } catch {
      return errorResponse("invalid_response", "The analysis service returned an invalid response.", 502);
    }
  } catch (error) {
    if (signal.aborted) {
      return errorResponse(
        operation === "uploads" ? "upload_timeout" : "analysis_timeout",
        operation === "uploads"
          ? "The upload request ended before confirmation. Refresh your files before retrying; preparation may still be finishing."
          : "The request ended before a result arrived. A running analysis may still be completing cleanup.",
        504,
      );
    }
    if (error instanceof BodyLimitError || error instanceof SyntaxError) {
      return errorResponse("invalid_response", "The analysis service returned an invalid response.", 502);
    }
    return errorResponse(
      "service_unavailable",
      "The analysis service could not be reached or returned an invalid result.",
      503,
    );
  }
}
