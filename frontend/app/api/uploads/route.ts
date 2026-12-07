import { errorResponse, forwardRequest, workspaceDenial } from "@/lib/server/gateway";
import { BodyLimitError, isSameOrigin, readBoundedBytes } from "@/lib/server/security";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 300;

const FILE_LIMIT = 4 * 1024 * 1024;
const MULTIPART_LIMIT = FILE_LIMIT + 64 * 1024;

/** Authenticate and bound the raw multipart body before parsing any file. */
export async function POST(request: Request): Promise<Response> {
  const denial = workspaceDenial(request);
  if (denial) return denial;
  if (!isSameOrigin(request)) {
    return errorResponse("forbidden_origin", "Upload files from this workspace.", 403);
  }
  const contentType = request.headers.get("content-type") ?? "";
  if (!/^multipart\/form-data\s*;/i.test(contentType)) {
    return errorResponse("unsupported_media_type", "Choose a CSV or Excel file to upload.", 415);
  }

  let form: FormData;
  try {
    const bytes = await readBoundedBytes(request, MULTIPART_LIMIT);
    form = await new Response(bytes, { headers: { "Content-Type": contentType } }).formData();
  } catch (error) {
    if (error instanceof BodyLimitError) {
      return errorResponse("upload_too_large", "Choose a file no larger than 4 MiB.", 413);
    }
    return errorResponse("invalid_upload", "The file could not be read. Choose it again and retry.", 422);
  }

  const entries = Array.from(form.entries());
  if (entries.length !== 1 || entries[0][0] !== "file" || typeof entries[0][1] === "string") {
    return errorResponse("invalid_upload", "Upload exactly one file at a time.", 422);
  }
  const file = entries[0][1];
  if (file.size === 0) {
    return errorResponse("empty_upload", "This file is empty. Choose a file containing financial data.", 422);
  }
  if (file.size > FILE_LIMIT) {
    return errorResponse("upload_too_large", "Choose a file no larger than 4 MiB.", 413);
  }
  if (file.name.length > 255 || /[/\\\0]/.test(file.name) || !/\.(?:csv|xlsx|xls)$/i.test(file.name)) {
    return errorResponse("unsupported_file", "Choose a CSV, XLSX, or XLS financial data file.", 422);
  }
  const upstream = new FormData();
  upstream.set("file", file, file.name);
  return forwardRequest("uploads", request, upstream);
}
