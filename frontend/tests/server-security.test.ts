import assert from "node:assert/strict";
import test from "node:test";

import {
  authorizeWorkspace,
  BodyLimitError,
  isSameOrigin,
  parseQueryBody,
  readBoundedBytes,
  readBoundedJson,
} from "../lib/server/security";

const credentials = {
  NODE_ENV: "production" as const,
  FRONTEND_USERNAME: "researcher",
  FRONTEND_PASSWORD: "synthetic-only-password-123",
};
const basic = (username: string, password: string) =>
  `Basic ${Buffer.from(`${username}:${password}`).toString("base64")}`;

test("production and partial configuration fail closed", () => {
  assert.equal(authorizeWorkspace(null, { NODE_ENV: "production" }), "unconfigured");
  assert.equal(authorizeWorkspace(null, { NODE_ENV: "test" }), "unconfigured");
  assert.equal(
    authorizeWorkspace(null, { NODE_ENV: "development", FRONTEND_USERNAME: "researcher" }),
    "unconfigured",
  );
  assert.equal(
    authorizeWorkspace(null, { ...credentials, FRONTEND_PASSWORD: "short" }),
    "unconfigured",
  );
  assert.equal(authorizeWorkspace(null, { NODE_ENV: "development" }), "allowed");
});

test("configured development and production both require correct Basic credentials", () => {
  assert.equal(authorizeWorkspace(null, credentials), "unauthorized");
  assert.equal(authorizeWorkspace("Bearer synthetic", credentials), "unauthorized");
  assert.equal(authorizeWorkspace("Basic !!!!", credentials), "unauthorized");
  assert.equal(authorizeWorkspace(basic("wrong", credentials.FRONTEND_PASSWORD), credentials), "unauthorized");
  assert.equal(authorizeWorkspace(basic(credentials.FRONTEND_USERNAME, "wrong"), credentials), "unauthorized");
  assert.equal(
    authorizeWorkspace(basic(credentials.FRONTEND_USERNAME, credentials.FRONTEND_PASSWORD), credentials),
    "allowed",
  );
  assert.equal(
    authorizeWorkspace(null, { ...credentials, NODE_ENV: "development" }),
    "unauthorized",
  );
});

test("same-origin mutation checks reject missing, malformed, and cross-site origins", () => {
  const request = (origin?: string, site?: string) => new Request("https://quant.example/api/analyze", {
    method: "POST",
    headers: { ...(origin ? { Origin: origin } : {}), ...(site ? { "Sec-Fetch-Site": site } : {}) },
  });
  assert.equal(isSameOrigin(request()), false);
  assert.equal(isSameOrigin(request("null")), false);
  assert.equal(isSameOrigin(request("https://other.example")), false);
  assert.equal(isSameOrigin(request("https://quant.example.evil.test")), false);
  assert.equal(isSameOrigin(request("https://quant.example", "cross-site")), false);
  assert.equal(isSameOrigin(request("https://quant.example", "same-origin")), true);
});

test("production mutations compare the browser Host rather than Next's internal bind address", () => {
  const request = (origin: string, host = "127.0.0.1:3000") => new Request("http://0.0.0.0:3000/api/uploads", {
    method: "POST",
    headers: { Origin: origin, Host: host, "Sec-Fetch-Site": "same-origin" },
  });
  assert.equal(isSameOrigin(request("http://127.0.0.1:3000")), true);
  assert.equal(isSameOrigin(request("http://localhost:3000", "localhost:3000")), true);
  assert.equal(isSameOrigin(request("http://[::1]:3000", "[::1]:3000")), true);
  for (const origin of ["http://0.0.0.0:3000", "https://127.0.0.1:3000", "http://127.0.0.1:3001", "http://other.example:3000"]) {
    assert.equal(isSameOrigin(request(origin)), false);
  }
});

test("forwarded headers cannot substitute an origin and malformed Host authorities fail closed", () => {
  const request = (origin: string, host = "quant.example") => new Request("https://internal.example/api/analyze", {
    method: "POST",
    headers: {
      Origin: origin,
      Host: host,
      "X-Forwarded-Host": "other.example",
      "X-Forwarded-Proto": "http",
      Forwarded: "host=other.example;proto=http",
    },
  });
  assert.equal(isSameOrigin(request("https://quant.example")), true);
  assert.equal(isSameOrigin(request("https://other.example")), false);
  assert.equal(isSameOrigin(request("http://other.example")), false);
  assert.equal(isSameOrigin(request("http://quant.example")), false);
  for (const host of ["", "quant.example,other.example", "user@quant.example", "quant.example/", "quant.example?ignored", "quant.example#ignored", "quant.example\\ignored", "quant.example:invalid", "quant.example:70000"]) {
    assert.equal(isSameOrigin(request("https://quant.example", host)), false);
  }
});

test("query validation accepts a trimmed question and rejects execution parameters", () => {
  assert.equal(parseQueryBody({ query: "  What is the moving average?  " }), "What is the moving average?");
  for (const value of [null, [], "question", { query: 7 }, { query: " " }, { query: "x".repeat(8001) }, { query: "valid", code: "print(1)" }]) {
    assert.throws(() => parseQueryBody(value), TypeError);
  }
});

test("bounded reads count encoded bytes and reject invalid JSON", async () => {
  assert.deepEqual(await readBoundedJson(new Response('{"query":"valid"}'), 64), { query: "valid" });
  await assert.rejects(readBoundedJson(new Response('"ééé"'), 7), BodyLimitError);
  await assert.rejects(readBoundedJson(new Response("not-json"), 64), SyntaxError);
  await assert.rejects(readBoundedJson(new Response(null), 64), SyntaxError);
});

test("bounded byte reads preserve binary Excel data without text decoding", async () => {
  const binary = Uint8Array.of(0x50, 0x4b, 0x00, 0xff, 0x80);
  assert.deepEqual(await readBoundedBytes(new Response(binary), binary.length), binary);
  await assert.rejects(readBoundedBytes(new Response(binary), binary.length - 1), BodyLimitError);
});

test("a declared oversized request is cancelled before it is buffered", async () => {
  let cancelled = false;
  const source = new Response(new ReadableStream({ cancel() { cancelled = true; } }), {
    headers: { "Content-Length": "4096" },
  });
  await assert.rejects(readBoundedJson(source, 64), BodyLimitError);
  assert.equal(cancelled, true);
});

test("stream limits also apply when Content-Length is absent or understated", async () => {
  for (const length of [undefined, "1"]) {
    let cancelled = false;
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new Uint8Array(40));
        controller.enqueue(new Uint8Array(40));
      },
      cancel() { cancelled = true; },
    });
    const source = new Response(stream, { headers: length ? { "Content-Length": length } : {} });
    await assert.rejects(readBoundedJson(source, 64), BodyLimitError);
    assert.equal(cancelled, true);
  }
});
