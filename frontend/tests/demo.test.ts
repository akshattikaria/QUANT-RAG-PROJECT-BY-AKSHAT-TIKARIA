import assert from "node:assert/strict";
import test from "node:test";

import { answerQuestion, replayExample, sameValue, type Execution, type Runner } from "../lib/demo/ask";
import { askGemini, DemoError, type ModelMessage } from "../lib/demo/gemini";

const KEY = "visitor-key-for-tests";
const MESSAGES: ModelMessage[] = [{ role: "system", text: "Rules" }, { role: "user", text: "Question" }, { role: "model", text: "Code" }, { role: "user", text: "Fix it" }];
const RESULT = { query: "Q", answer: "Two", value: 2, unit: "$", as_of: "2026-11-30", attempts: 1, code: "print(2)", sources: [{ file: "a.parquet" }], reviews: [] };
const PROGRAM = { status: "run_program" as const, code: "print(2)", files: ["a.parquet"], checksums: { "a.parquet": "0" } };
const signal = new AbortController().signal;

function reply(body: unknown, status = 200): typeof fetch {
  return async () => new Response(JSON.stringify(body), { status });
}

test("the key travels only in a header, to Google, and never in the address or body", async () => {
  let address = "";
  let init: RequestInit = {};
  const text = await askGemini("gemini-test", KEY, MESSAGES, signal, async (input, options) => {
    address = String(input);
    init = options ?? {};
    return new Response(JSON.stringify({ candidates: [{ content: { parts: [{ text: "hidden", thought: true }, { text: "print(" }, { text: "1)" }] } }] }));
  });
  assert.equal(text, "print(1)");
  assert.equal(address, "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent");
  assert.equal((init.headers as Record<string, string>)["x-goog-api-key"], KEY);
  assert.ok(!String(init.body).includes(KEY));
  assert.deepEqual(JSON.parse(String(init.body)), {
    systemInstruction: { parts: [{ text: "Rules" }] },
    contents: [{ role: "user", parts: [{ text: "Question" }] }, { role: "model", parts: [{ text: "Code" }] }, { role: "user", parts: [{ text: "Fix it" }] }],
  });
});

test("Google's errors become plain messages without the key or the raw reply", async () => {
  const cases: [unknown, number, RegExp][] = [
    [{ error: { details: [{ reason: "API_KEY_INVALID" }], message: `bad ${KEY}` } }, 400, /didn’t accept that key/],
    [{ error: { message: KEY } }, 403, /didn’t accept that key/],
    [{ error: { message: KEY } }, 429, /reached its limit/],
    [{ error: { message: KEY } }, 503, /busy/],
    [{ error: { message: KEY } }, 400, /couldn’t handle/],
  ];
  for (const [body, status, expected] of cases) {
    await assert.rejects(askGemini("m", KEY, MESSAGES, signal, reply(body, status)), (failure: Error) =>
      failure instanceof DemoError && expected.test(failure.message) && !failure.message.includes(KEY));
  }
  await assert.rejects(askGemini("m", KEY, MESSAGES, signal, async () => { throw new TypeError(KEY); }), /couldn’t be reached/);
});

test("a blocked or empty Gemini reply is left for the agent to handle", async () => {
  assert.equal(await askGemini("m", KEY, MESSAGES, signal, reply({ promptFeedback: { blockReason: "OTHER" } })), "");
});

test("a question goes through writing, running and repair, and the runner never gets the key", async () => {
  const seen: unknown[] = [];
  const stages: string[] = [];
  const runner: Runner = {
    async step(question, replies, executions) {
      seen.push(structuredClone([question, replies, executions]));
      if (replies.length > executions.length) return { ...PROGRAM, code: replies.at(-1) ?? "" };
      if (executions.at(-1)?.success) return { status: "answered", result: RESULT };
      return { status: "ask_model", messages: MESSAGES };
    },
    async run(program): Promise<Execution> {
      seen.push(program);
      return program.code === "good" ? { success: true, output: "{}", error: null } : { success: false, output: "", error: "KeyError" };
    },
  };
  const written = ["bad", "good"];
  const outcome = await answerQuestion("Q", runner, async () => written.shift() ?? "", (stage) => stages.push(stage));
  assert.equal(outcome.kind === "answer" && outcome.result.value, 2);
  assert.deepEqual(stages, ["loading", "writing", "running", "writing", "running"]);
  assert.ok(!JSON.stringify(seen).includes(KEY));
});

test("declines are shown and repeated failures end the question", async () => {
  const runner = (step: Awaited<ReturnType<Runner["step"]>>): Runner => ({ step: async () => step, run: async () => ({ success: false, output: "", error: "x" }) });
  assert.deepEqual(await answerQuestion("Q", runner({ status: "declined", reason: "No rent." }), async () => "", () => {}), { kind: "declined", reason: "No rent." });
  await assert.rejects(answerQuestion("Q", runner({ status: "failed" }), async () => "", () => {}), DemoError);
  // A runner that never finishes must not keep spending the visitor's allowance.
  let calls = 0;
  await assert.rejects(answerQuestion("Q", runner({ status: "ask_model", messages: MESSAGES }), async () => { calls += 1; return ""; }, () => {}), DemoError);
  assert.ok(calls <= 10);
});

test("an example uses its saved program once and never calls Gemini", async () => {
  const example = { label: "L", question: "Q", code: "saved" };
  const programs: string[] = [];
  const runner: Runner = {
    async step(_question, replies, executions) {
      if (!replies.length || executions.length) return { status: "ask_model", messages: MESSAGES };
      return { ...PROGRAM, code: replies[0] };
    },
    async run(program) { programs.push(program.code); return { success: false, output: "", error: "x" }; },
  };
  await assert.rejects(replayExample(example, runner, () => {}), /saved program/);
  assert.deepEqual(programs, ["saved"]);
});

test("saved and recalculated values may differ only by rounding in the last digit", () => {
  assert.ok(sameValue(0.1 + 0.2, 0.3));
  assert.ok(sameValue({ a: 1, b: [2, 3] }, { a: 1, b: [2, 3] }));
  assert.ok(!sameValue(100, 100.01));
  assert.ok(!sameValue({ a: 1 }, { b: 1 }));
  assert.ok(!sameValue([1], 1));
});
