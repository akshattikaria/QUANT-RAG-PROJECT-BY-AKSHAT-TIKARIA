import { forwardRequest } from "@/lib/server/gateway";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 30;

export async function GET(request: Request): Promise<Response> {
  return forwardRequest("datasets", request);
}
