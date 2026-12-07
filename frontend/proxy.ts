import { NextRequest, NextResponse } from "next/server";

import { authorizeWorkspace } from "@/lib/server/security";

/** Keep both the workspace and its paid-query relay behind the same boundary. */
export function proxy(request: NextRequest) {
  const access = authorizeWorkspace(request.headers.get("authorization"));
  if (access === "unconfigured") {
    return NextResponse.json(
      {
        error: {
          code: "workspace_unconfigured",
          message: "Configure the workspace access credentials before serving this application.",
        },
      },
      { status: 503, headers: { "Cache-Control": "no-store" } },
    );
  }
  if (access === "unauthorized") {
    return NextResponse.json(
      { error: { code: "authentication_required", message: "Workspace sign-in is required." } },
      {
        status: 401,
        headers: {
          "WWW-Authenticate": 'Basic realm="Quant-RAG workspace", charset="UTF-8"',
          "Cache-Control": "no-store",
        },
      },
    );
  }
  const response = NextResponse.next();
  response.headers.set("Cache-Control", "no-store");
  return response;
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
