import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { numericRows, parseAnalysisResult, parseDatasets, parseFailureReviews, parseReviews } from "../lib/contracts";

const approval = {
  attempt: 2,
  code_sha256: createHash("sha256").update("print(2)").digest("hex"),
  decision: "approved",
  critique: "The proposed trailing calculation has no identified quantitative flaws.",
  findings: [],
};
const revision = {
  ...approval,
  attempt: 1,
  decision: "revision_required",
  critique: "The window includes an observation unavailable at the decision date.",
  findings: [{ category: "lookahead_bias", message: "Use only observations available before the trade." }],
};

const fixture = {
  request_id: "synthetic-test-request",
  query: "Calculate the mean of the synthetic fixture.",
  answer: "The two synthetic observations have a mean of 2.",
  value: 2,
  unit: "fixture units",
  as_of: "2000-01-02",
  attempts: 2,
  code: "print(2)",
  sources: [{ file: "fixture.parquet", ticker: "TEST" }],
  reviews: [revision, approval],
};

test("accepts scalar and nested numeric results while omitting unknown fields", () => {
  const output = parseAnalysisResult({ ...fixture, value: { A: [1, 2], B: { risk: 0.5 } }, private_detail: "discard" });
  assert.deepEqual(numericRows(output.value), [
    { label: "A / 0", value: 1 }, { label: "A / 1", value: 2 }, { label: "B / risk", value: 0.5 },
  ]);
  assert.equal("private_detail" in output, false);
});

test("rejects non-numeric, non-finite, empty and excessively nested results", () => {
  let deep: unknown = 1;
  for (let index = 0; index < 14; index++) deep = [deep];
  for (const value of [null, true, "2", [], {}, NaN, Infinity, { A: [2, false] }, deep]) {
    assert.throws(() => parseAnalysisResult({ ...fixture, value }), /Invalid analysis/);
  }
});

test("rejects malformed provenance and impossible dates", () => {
  for (const override of [{ as_of: "2000-02-30" }, { attempts: 0 }, { sources: [] }, { code: "" }, { request_id: "" }]) {
    assert.throws(() => parseAnalysisResult({ ...fixture, ...override }), /Invalid analysis/);
  }
});

test("dataset responses preserve an honest empty state and strict types", () => {
  assert.deepEqual(parseDatasets({ datasets: [], ready: false }), { datasets: [], ready: false });
  const dataset = { ticker: "TEST", kind: "prices", filename: "fixture.parquet", rows: 2, date_start: "2000-01-01", date_end: "2000-01-02", fetched_at: "2000-01-03T00:00:00Z" };
  assert.equal(parseDatasets({ datasets: [dataset], ready: true }).datasets[0].rows, 2);
  assert.throws(() => parseDatasets({ datasets: [{ ...dataset, rows: "2" }], ready: true }), /Invalid dataset/);
  assert.throws(() => parseDatasets({ datasets: [{ ...dataset, kind: "invented" }], ready: true }), /Invalid dataset/);
});

test("review audits preserve ordered critiques and discard unknown fields", () => {
  const output = parseAnalysisResult({ ...fixture, reviews: [
    { ...revision, private_state: "discard", findings: [{ ...revision.findings[0], private_state: "discard" }] },
    approval,
  ] });
  assert.deepEqual(output.reviews, [revision, approval]);
  assert.deepEqual(parseFailureReviews({ reviews: [revision] }), [revision]);
  assert.deepEqual(parseFailureReviews({ error: { code: "unavailable" } }), []);
});

test("results without a review are accepted, but a review must end in approval", () => {
  assert.deepEqual(parseAnalysisResult({ ...fixture, reviews: [] }).reviews, []);
  for (const reviews of [undefined, null, [revision], [approval, revision],
    [{ ...approval, attempt: 1 }], [{ ...approval, decision: "error" }],
    [{ ...approval, attempt: 1, decision: "error" }, approval],
  ]) {
    assert.throws(() => parseAnalysisResult({ ...fixture, reviews }), /Invalid analysis/);
  }
});

test("review contracts reject malformed, contradictory and unbounded records", () => {
  const malformed = [
    { attempt: 0 }, { attempt: 11 }, { attempt: "2" }, { attempt: 1.5 },
    { code_sha256: "bad" }, { code_sha256: "A".repeat(64) },
    { decision: "invented" }, { decision: ["approved"] },
    { critique: " " }, { critique: "x".repeat(2001) },
    { findings: revision.findings }, { decision: "revision_required" },
    { decision: "revision_required", findings: [{ category: "invented", message: "Wrong." }] },
    { decision: "revision_required", findings: [{ category: ["other"], message: "Wrong." }] },
    { decision: "revision_required", findings: [{ category: "other", message: "x".repeat(1501) }] },
    { decision: "revision_required", findings: Array.from({ length: 9 }, () => revision.findings[0]) },
  ];
  for (const change of malformed) {
    assert.throws(() => parseReviews([{ ...approval, ...change }]), /Invalid reviewer/);
  }
  assert.throws(() => parseReviews([approval, approval]), /Invalid reviewer/);
  assert.throws(() => parseReviews([approval], 1), /Invalid reviewer/);
  assert.throws(() => parseReviews(Array.from({ length: 11 }, (_, index) => ({ ...approval, attempt: index + 1 }))), /Invalid reviewer/);
  assert.throws(() => parseFailureReviews({ reviews: "approved" }), /Invalid reviewer/);
});
