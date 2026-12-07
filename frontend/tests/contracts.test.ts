import assert from "node:assert/strict";
import test from "node:test";
import { numericRows, parseAnalysisResult, parseDatasets } from "../lib/contracts";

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
