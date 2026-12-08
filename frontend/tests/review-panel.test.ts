import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import test from "node:test";

import type { ReviewRecord } from "../lib/contracts";

// The gateway suite uses react-server conditions for its server-only imports.
// Render browser components in an isolated normal React process, without a shell
// or production credentials, while keeping the shared npm test command intact.
const renderProgram = `
  import { readFileSync } from "node:fs";
  import { createElement } from "react";
  import { renderToStaticMarkup } from "react-dom/server";
  import { ReviewPanel } from "./components/review-panel.tsx";
  const properties = JSON.parse(readFileSync(0, "utf8"));
  process.stdout.write(renderToStaticMarkup(createElement(ReviewPanel, properties)));
`;

function render(reviews: ReviewRecord[], failed = false): string {
  const child = spawnSync(process.execPath, ["--import", "tsx", "--input-type=module", "-e", renderProgram], {
    cwd: fileURLToPath(new URL("../", import.meta.url)),
    input: JSON.stringify({ reviews, failed }),
    encoding: "utf8",
    maxBuffer: 1024 * 1024,
    timeout: 10_000,
    env: {
      PATH: process.env.PATH,
      SYSTEMROOT: process.env.SYSTEMROOT,
      WINDIR: process.env.WINDIR,
      NODE_ENV: "test",
    },
  });
  assert.equal(child.error, undefined, child.error?.message);
  assert.equal(child.status, 0, child.stderr);
  return child.stdout;
}

const revision: ReviewRecord = {
  attempt: 1,
  code_sha256: "a".repeat(64),
  decision: "revision_required",
  critique: "The signal contains future observations.",
  findings: [{ category: "lookahead_bias", message: "Use only observations available before each trade." }],
};
const approval: ReviewRecord = {
  attempt: 2,
  code_sha256: "b".repeat(64),
  decision: "approved",
  critique: "The revised calculation uses a trailing window with the required observations.",
  findings: [],
};

test("review audit is collapsed initially and distinguishes rejected and approved attempts", () => {
  const markup = render([revision, approval]);
  assert.match(markup, /Reviewer Critique/);
  assert.match(markup, /<details\b/);
  assert.doesNotMatch(markup, /<details\b[^>]*\bopen(?:[\s=>])/);
  assert.match(markup, /Rewrite requested/i);
  assert.match(markup, /Approved/i);
  assert.match(markup, /The signal contains future observations\./);
  assert.match(markup, /Use only observations available before each trade\./);
  assert.match(markup, /The revised calculation uses a trailing window/);
});

test("reviewer critique and findings are escaped text rather than executable HTML", () => {
  const markup = render([{
    ...revision,
    critique: "<script>globalThis.compromised = true</script>",
    findings: [{ category: "data_leakage", message: '<img src=x onerror="alert(1)">' }],
  }], true);
  assert.doesNotMatch(markup, /<script>|<img\b/);
  assert.match(markup, /&lt;script&gt;/);
  assert.match(markup, /&lt;img/);
});

test("failed and unavailable reviews are not presented as approved", () => {
  const markup = render([{
    attempt: 1,
    code_sha256: "c".repeat(64),
    decision: "error",
    critique: "The reviewer could not complete its assessment. This program was not executed.",
    findings: [],
  }], true);
  assert.match(markup, /Reviewer Critique/);
  assert.match(markup, /Review unavailable/i);
  assert.match(markup, /not executed/i);
  assert.doesNotMatch(markup, />Approved</);
});

test("missing audit does not imply review approval", () => {
  const markup = render([], true);
  assert.match(markup, /No reviewer assessment is available/i);
  assert.doesNotMatch(markup, />Approved</);
});
