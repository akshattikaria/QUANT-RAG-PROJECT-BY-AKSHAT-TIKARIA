import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test, { type TestContext } from "node:test";

import { POST } from "../app/api/analyze/route";
import { GET } from "../app/api/datasets/route";
import { POST as UPLOAD } from "../app/api/uploads/route";
import { forwardRequest } from "../lib/server/gateway";

const username = "test-researcher";
const password = "synthetic-workspace-password-only";
const token = "synthetic-backend-token-for-tests-only";
const authorization = `Basic ${Buffer.from(`${username}:${password}`).toString("base64")}`;
const analysis = {
  request_id: "9e97b852a6814acda07f5c6e2ee685bc",
  query: "Synthetic fixture mean?",
  answer: "Computed against an explicitly synthetic test fixture.",
  value: 2,
  unit: "test units",
  as_of: "2000-01-02",
  attempts: 1,
  code: "print('test protocol only')",
  sources: [{ file: "fixture.parquet", ticker: "TEST", kind: "prices" }],
  reviews: [{
    attempt: 1,
    code_sha256: createHash("sha256").update("print('test protocol only')").digest("hex"),
    decision: "approved",
    critique: "No quantitative flaw identified in the scripted test candidate.",
    findings: [],
  }],
};

function configure(t: TestContext): void {
  const values = {
    NODE_ENV: "production",
    FRONTEND_USERNAME: username,
    FRONTEND_PASSWORD: password,
    API_TOKEN: token,
    API_BASE_URL: "https://backend.example",
  };
  const previous = Object.fromEntries(Object.keys(values).map((key) => [key, process.env[key]]));
  Object.assign(process.env, values);
  t.after(() => {
    for (const [key, value] of Object.entries(previous)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });
}

function browserRequest(body: unknown = { query: analysis.query }): Request {
  return new Request("https://workspace.example/api/analyze", {
    method: "POST",
    headers: {
      Authorization: authorization,
      Origin: "https://workspace.example",
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

test("analysis relay forwards only the bounded query and server token to a fixed endpoint", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async (input: string | URL | Request, init?: RequestInit) => {
    assert.equal(input, "https://backend.example/v1/queries");
    assert.equal(init?.method, "POST");
    assert.equal(init?.redirect, "error");
    assert.equal(init?.cache, "no-store");
    const headers = new Headers(init?.headers);
    assert.equal(headers.get("authorization"), `Bearer ${token}`);
    assert.notEqual(headers.get("authorization"), authorization);
    assert.deepEqual(JSON.parse(String(init?.body)), { query: analysis.query });
    assert.ok(init?.signal instanceof AbortSignal);
    return Response.json({ ...analysis, internal_config: "must not be forwarded" });
  });
  const response = await POST(browserRequest({ query: `  ${analysis.query}  ` }));
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.deepEqual(await response.json(), analysis);
  assert.equal(upstream.mock.calls.length, 1);
});

test("dataset relay validates the backend catalog without forwarding browser credentials", async (t) => {
  configure(t);
  const datasets = {
    datasets: [{ ticker: "TEST", kind: "prices", filename: "fixture.parquet", rows: 2,
      date_start: "2000-01-01", date_end: "2000-01-02", fetched_at: "2000-01-03T00:00:00Z" }],
    ready: true,
  };
  t.mock.method(globalThis, "fetch", async (input: string | URL | Request, init?: RequestInit) => {
    assert.equal(input, "https://backend.example/v1/datasets");
    assert.equal(init?.method, "GET");
    assert.equal(new Headers(init?.headers).get("authorization"), `Bearer ${token}`);
    return Response.json(datasets);
  });
  const response = await GET(new Request("https://workspace.example/api/datasets", {
    headers: { Authorization: authorization },
  }));
  assert.deepEqual(await response.json(), datasets);
});

test("route authentication is enforced before body parsing even when Next proxy is bypassed", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async () => { throw new Error("Unexpected network access"); });
  const request = new Request("https://workspace.example/api/analyze", {
    method: "POST", body: "not-json", headers: { Origin: "https://workspace.example" },
  });
  const response = await POST(request);
  assert.equal(response.status, 401);
  assert.match(response.headers.get("www-authenticate") ?? "", /^Basic /);
  assert.equal(request.bodyUsed, false);
  assert.equal(upstream.mock.calls.length, 0);
});

test("production relay rejects missing access credentials or backend configuration", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async () => { throw new Error("Unexpected network access"); });
  delete process.env.FRONTEND_PASSWORD;
  assert.equal((await POST(browserRequest())).status, 503);
  process.env.FRONTEND_PASSWORD = password;
  for (const base of ["http://remote.example", "https://user:password@backend.example", "https://backend.example?redirect=elsewhere", "invalid url"]) {
    process.env.API_BASE_URL = base;
    assert.equal((await POST(browserRequest())).status, 503);
  }
  process.env.API_BASE_URL = "https://backend.example";
  delete process.env.API_TOKEN;
  assert.equal((await POST(browserRequest())).status, 503);
  assert.equal(upstream.mock.calls.length, 0);
});

test("same-origin, content type, query shape and body byte limits are enforced before paid work", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async () => { throw new Error("Unexpected network access"); });
  const crossSite = browserRequest();
  crossSite.headers.set("Origin", "https://other.example");
  assert.equal((await POST(crossSite)).status, 403);
  const plainText = browserRequest();
  plainText.headers.set("Content-Type", "text/plain");
  assert.equal((await POST(plainText)).status, 415);
  assert.equal((await POST(browserRequest({ query: "valid", code: "print(1)" }))).status, 422);
  assert.equal((await POST(browserRequest({ query: "x".repeat(40_000) }))).status, 413);
  assert.equal(upstream.mock.calls.length, 0);
});

test("upstream error messages are sanitized and valid request correlation survives", async (t) => {
  configure(t);
  let status = 429;
  t.mock.method(globalThis, "fetch", async () => Response.json({
    error: { message: `secret ${token} and raw generated code`, request_id: analysis.request_id },
  }, { status, headers: { "X-Request-ID": analysis.request_id } }));
  for (const [upstream, expected] of [[429, 429], [422, 422], [504, 504], [401, 503], [503, 503], [500, 502]]) {
    status = upstream;
    const response = await POST(browserRequest());
    assert.equal(response.status, expected);
    assert.equal(response.headers.get("x-request-id"), analysis.request_id);
    if (status === 429) assert.equal(response.headers.get("retry-after"), "5");
    const payload = await response.text();
    assert.equal(payload.includes(token), false);
    assert.equal(payload.includes("raw generated code"), false);
  }
});

test("analysis failures retain only bounded reviewer critiques and sanitized errors", async (t) => {
  configure(t);
  const reviews = [{
    ...analysis.reviews[0],
    decision: "revision_required",
    critique: "The signal uses future observations.",
    findings: [{ category: "lookahead_bias", message: "Shift positions to the next trading period." }],
  }];
  t.mock.method(globalThis, "fetch", async () => Response.json({
    error: { message: `Private exception ${token}`, traceback: "Do not disclose." },
    reviews: reviews.map((review) => ({ ...review, private_details: token,
      findings: review.findings.map((finding) => ({ ...finding, hidden: token })),
    })),
    internal_state: token,
  }, { status: 422, headers: { "X-Request-ID": analysis.request_id } }));
  const response = await POST(browserRequest());
  assert.equal(response.status, 422);
  const payload = await response.json();
  assert.deepEqual(payload.reviews, reviews);
  assert.equal(payload.error.code, "analysis_failed");
  assert.equal(payload.error.request_id, analysis.request_id);
  assert.equal(JSON.stringify(payload).includes(token), false);
  assert.equal(JSON.stringify(payload).includes("Do not disclose."), false);
});

test("a result without a review reaches the browser with an empty review list", async (t) => {
  configure(t);
  t.mock.method(globalThis, "fetch", async () => Response.json({ ...analysis, reviews: [] }));
  const response = await POST(browserRequest());
  assert.equal(response.status, 200);
  assert.deepEqual((await response.json()).reviews, []);
});

test("malformed failure reviews and review-to-code mismatches cannot reach the browser", async (t) => {
  configure(t);
  const responses = [
    () => Response.json({ ...analysis, code: "print('unreviewed replacement')" }),
    () => Response.json({ ...analysis, reviews: undefined }),
    () => Response.json({ reviews: [{ ...analysis.reviews[0], critique: "x".repeat(2001) }] }, { status: 422 }),
    () => Response.json({ reviews: [{ ...analysis.reviews[0], decision: "revision_required" }] }, { status: 422 }),
    () => Response.json({ reviews: "approved" }, { status: 422 }),
    () => new Response("<html>Private backend detail</html>", { status: 422, headers: { "Content-Type": "text/html" } }),
    () => new Response('{"reviews":' + '"' + "x".repeat(2 * 1024 * 1024) + '"}', { status: 422, headers: { "Content-Type": "application/json" } }),
  ];
  let index = 0;
  t.mock.method(globalThis, "fetch", async () => responses[index++]());
  for (let count = 0; count < responses.length; count++) {
    const response = await POST(browserRequest());
    assert.equal(response.status, 502);
    assert.equal((await response.text()).includes("Private backend detail"), false);
  }
});

test("malformed, non-JSON, oversized or invalid numeric responses cannot reach the UI", async (t) => {
  configure(t);
  const responses = [
    () => new Response("not-json", { headers: { "Content-Type": "application/json" } }),
    () => new Response("<html>error</html>", { headers: { "Content-Type": "text/html" } }),
    () => Response.json({ ...analysis, value: "invented value" }),
    () => new Response('"' + "x".repeat(2 * 1024 * 1024) + '"', { headers: { "Content-Type": "application/json" } }),
  ];
  let next = 0;
  t.mock.method(globalThis, "fetch", async () => responses[next++]());
  for (let index = 0; index < responses.length; index++) {
    assert.equal((await POST(browserRequest())).status, 502);
  }
});

test("backend exceptions and client cancellation never disclose exception content", async (t) => {
  configure(t);
  t.mock.method(globalThis, "fetch", async (_input: string | URL | Request, init?: RequestInit) => {
    if (init?.signal?.aborted) throw init.signal.reason;
    throw new Error(`Private backend exception ${token}`);
  });
  const failure = await POST(browserRequest());
  assert.equal(failure.status, 503);
  assert.equal((await failure.text()).includes(token), false);
  const controller = new AbortController();
  controller.abort();
  const request = new Request("https://workspace.example/api/analyze", {
    method: "POST", headers: { Authorization: authorization }, signal: controller.signal,
  });
  assert.equal((await forwardRequest("analyze", request, analysis.query)).status, 504);
});

const uploadResult = {
  dataset: {
    ticker: "U1234567890ABCD",
    kind: "custom",
    filename: "upload_1234567890abcdef1234567890abcdef.parquet",
    rows: 2,
    date_start: "2000-01-01",
    date_end: "2000-01-02",
    fetched_at: "2000-01-03T00:00:00Z",
    display_name: "quarterly revenue.csv",
    upload_id: "1234567890abcdef1234567890abcdef",
  },
  columns: [{ name: "Revenue", type: "number", note: '"$1,200" was read as 1200' }],
  warnings: [],
  ready: true,
};

function uploadRequest(form?: FormData): Request {
  const body = form ?? new FormData();
  if (!form) body.set("file", new File(["Date,Revenue\n2000-01-01,1\n2000-01-02,3\n"], "quarterly revenue.csv", { type: "text/csv" }));
  return new Request("https://workspace.example/api/uploads", {
    method: "POST",
    headers: { Authorization: authorization, Origin: "https://workspace.example" },
    body,
  });
}

test("upload relay sends one multipart file with only the server credential and validates metadata", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async (input: string | URL | Request, init?: RequestInit) => {
    assert.equal(input, "https://backend.example/v1/uploads");
    assert.equal(init?.method, "POST");
    const headers = new Headers(init?.headers);
    assert.equal(headers.get("authorization"), `Bearer ${token}`);
    assert.equal(headers.has("content-type"), false, "fetch must generate the outgoing boundary");
    assert.ok(init?.body instanceof FormData);
    const entries = Array.from(init.body.entries());
    assert.equal(entries.length, 1);
    assert.equal(entries[0][0], "file");
    assert.ok(entries[0][1] instanceof File);
    assert.equal(entries[0][1].name, "quarterly revenue.csv");
    assert.match(await entries[0][1].text(), /Revenue/);
    return Response.json({ ...uploadResult, private_config: "not public" });
  });
  const result = await UPLOAD(uploadRequest());
  assert.equal(result.status, 201);
  assert.deepEqual(await result.json(), uploadResult);
  assert.equal(upstream.mock.calls.length, 1);
});

test("upload authentication and same-origin validation happen before file parsing", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async () => { throw new Error("Unexpected upload"); });
  const unauthenticated = uploadRequest();
  unauthenticated.headers.delete("authorization");
  assert.equal((await UPLOAD(unauthenticated)).status, 401);
  assert.equal(unauthenticated.bodyUsed, false);
  const otherSite = uploadRequest();
  otherSite.headers.set("origin", "https://other.example");
  assert.equal((await UPLOAD(otherSite)).status, 403);
  assert.equal(otherSite.bodyUsed, false);
  assert.equal(upstream.mock.calls.length, 0);
});

test("upload route rejects malformed multipart, extra fields, duplicate files and unsupported extensions", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async () => { throw new Error("Unexpected upload"); });
  const badType = uploadRequest();
  badType.headers.set("content-type", "text/plain");
  assert.equal((await UPLOAD(badType)).status, 415);
  const missingBoundary = uploadRequest();
  missingBoundary.headers.set("content-type", "multipart/form-data; boundary=wrong");
  assert.equal((await UPLOAD(missingBoundary)).status, 422);
  for (const variant of ["extra", "duplicate", "unsupported", "empty", "text"] as const) {
    const body = new FormData();
    body.append("file", variant === "text" ? "not a file" : new File([variant === "empty" ? "" : "value\n1"], variant === "unsupported" ? "data.py" : "data.csv"));
    if (variant === "extra") body.set("code", "print(1)");
    if (variant === "duplicate") body.append("file", new File(["value\n2"], "second.csv"));
    assert.equal((await UPLOAD(uploadRequest(body))).status, 422, variant);
  }
  assert.equal(upstream.mock.calls.length, 0);
});

test("upload route rejects oversized declared and streamed bodies before forwarding", async (t) => {
  configure(t);
  const upstream = t.mock.method(globalThis, "fetch", async () => { throw new Error("Unexpected upload"); });
  const declared = uploadRequest();
  declared.headers.set("content-length", String(5 * 1024 * 1024));
  assert.equal((await UPLOAD(declared)).status, 413);
  let cancelled = false;
  const streamed = new Request("https://workspace.example/api/uploads", {
    method: "POST", duplex: "half",
    headers: { Authorization: authorization, Origin: "https://workspace.example", "Content-Type": "multipart/form-data; boundary=test" },
    body: new ReadableStream<Uint8Array>({
      start(controller) { controller.enqueue(new Uint8Array(5 * 1024 * 1024)); },
      cancel() { cancelled = true; },
    }),
  } as RequestInit);
  assert.equal((await UPLOAD(streamed)).status, 413);
  assert.equal(cancelled, true);
  const body = new FormData();
  body.set("file", new File([new Uint8Array(4 * 1024 * 1024 + 1)], "too-large.csv"));
  assert.equal((await UPLOAD(uploadRequest(body))).status, 413);
  assert.equal(upstream.mock.calls.length, 0);
});

test("a file exactly at the 4 MiB limit remains accepted within the multipart envelope", async (t) => {
  configure(t);
  t.mock.method(globalThis, "fetch", async (_input: string | URL | Request, init?: RequestInit) => {
    assert.ok(init?.body instanceof FormData);
    const file = init.body.get("file");
    assert.ok(file instanceof File);
    assert.equal(file.size, 4 * 1024 * 1024);
    return Response.json(uploadResult, { status: 201 });
  });
  const body = new FormData();
  body.set("file", new File([new Uint8Array(4 * 1024 * 1024)], "limit.csv"));
  const response = await UPLOAD(uploadRequest(body));
  assert.equal(response.status, 201);
  assert.deepEqual(await response.json(), uploadResult);
});

test("upload failures are actionable and never echo upstream secret text", async (t) => {
  configure(t);
  let status = 422;
  t.mock.method(globalThis, "fetch", async () => Response.json({ error: { message: token } }, {
    status, headers: { "X-Request-ID": analysis.request_id },
  }));
  for (const expected of [413, 409, 422, 429, 504]) {
    status = expected;
    const response = await UPLOAD(uploadRequest());
    assert.equal(response.status, expected);
    assert.equal(response.headers.get("x-request-id"), analysis.request_id);
    assert.equal((await response.text()).includes(token), false);
  }
});

test("invalid uploaded dataset metadata is rejected before reaching the browser", async (t) => {
  configure(t);
  t.mock.method(globalThis, "fetch", async () => Response.json({ ...uploadResult, dataset: { ...uploadResult.dataset, rows: -5 } }));
  assert.equal((await UPLOAD(uploadRequest())).status, 502);
});

test("a declined question shows its reason, and a malformed one shows nothing", async (t) => {
  configure(t);
  const reason = "The data covers one year, so a five-year return cannot be calculated.";
  let message: unknown = reason;
  t.mock.method(globalThis, "fetch", async () => Response.json({
    error: { code: "analysis_declined", message, hidden: token }, reviews: analysis.reviews,
  }, { status: 422, headers: { "X-Request-ID": analysis.request_id } }));
  const response = await POST(browserRequest());
  const payload = await response.json();
  assert.equal(response.status, 422);
  assert.equal(payload.error.code, "analysis_declined");
  assert.equal(payload.error.message, reason);
  assert.equal(JSON.stringify(payload).includes(token), false);
  message = "x".repeat(501);
  assert.equal((await POST(browserRequest())).status, 502);
});

test("a rejected file shows its specific reason but never other backend details", async (t) => {
  configure(t);
  let error: Record<string, unknown> = { code: "invalid_upload", message: "Data row 2 has 1 instead of 2.", traceback: token };
  t.mock.method(globalThis, "fetch", async () => Response.json({ error, hidden: token }, { status: 422 }));
  const rejected = await UPLOAD(uploadRequest());
  const payload = await rejected.json();
  assert.equal(rejected.status, 422);
  assert.equal(payload.error.message, "Data row 2 has 1 instead of 2.");
  assert.equal(JSON.stringify(payload).includes(token), false);
  error = { code: "internal", message: token };
  const generic = await (await UPLOAD(uploadRequest())).json();
  assert.match(generic.error.message, /could not be prepared/);
});
