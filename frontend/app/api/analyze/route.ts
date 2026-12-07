import { errorResponse, forwardRequest, workspaceDenial } from "@/lib/server/gateway";
import { BodyLimitError, isSameOrigin, parseQueryBody, readBoundedJson } from "@/lib/server/security";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

/** The proxy authenticates this route before any paid backend work can start. */
export async function POST(request: Request): Promise<Response> {
  const denial = workspaceDenial(request);
  if (denial) return denial;
  if (!isSameOrigin(request)) {
    return errorResponse("forbidden_origin", "Submit analysis requests from this workspace.", 403);
  }
  if (!/^application\/json(?:\s*;|$)/i.test(request.headers.get("content-type") ?? "")) {
    return errorResponse("unsupported_media_type", "Submit the query as JSON.", 415);
  }
  let query: string;
  try {
    query = parseQueryBody(await readBoundedJson(request, 32 * 1024));
  } catch (error) {
    if (error instanceof BodyLimitError) {
      return errorResponse("request_too_large", "The request body exceeds 32 KiB.", 413);
    }
    return errorResponse("invalid_query", "Enter a question between 1 and 8000 characters.", 422);
  }
  return forwardRequest("analyze", request, query);
}
