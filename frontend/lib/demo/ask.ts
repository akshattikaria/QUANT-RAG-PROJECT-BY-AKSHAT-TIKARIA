import { parseAnalysisResult, type AnalysisResult, type NumericValue } from "@/lib/contracts";
import { DemoError, type ModelMessage } from "./gemini";

export interface Execution { success: boolean; output: string; error: string | null }
export interface Program { code: string; files: string[]; checksums: Record<string, string> }

type Step =
  | { status: "ask_model"; messages: ModelMessage[] }
  | ({ status: "run_program" } & Program)
  | { status: "answered"; result: Record<string, unknown> }
  | { status: "declined"; reason: string }
  | { status: "failed" };

/** The Python side: decides what happens next and runs programs. It never sees the key. */
export interface Runner {
  step(question: string, replies: string[], executions: Execution[]): Promise<Step>;
  run(program: Program): Promise<Execution>;
}

export type Outcome = { kind: "answer"; result: AnalysisResult } | { kind: "declined"; reason: string };
export type Stage = "loading" | "writing" | "running";

export interface Example { label: string; question: string; code: string; result?: Record<string, unknown>; declined?: string }

// Three attempts need at most three replies, three runs and the steps between them.
const MAXIMUM_STEPS = 10;

export function toResult(result: Record<string, unknown>): AnalysisResult {
  return parseAnalysisResult({ ...result, request_id: crypto.randomUUID() });
}

/** Take one question from the first request to a checked answer. */
export async function answerQuestion(
  question: string, runner: Runner, model: (messages: ModelMessage[]) => Promise<string>, onStage: (stage: Stage) => void,
): Promise<Outcome> {
  const replies: string[] = [];
  const executions: Execution[] = [];
  onStage("loading");
  for (let count = 0; count < MAXIMUM_STEPS; count += 1) {
    const step = await runner.step(question, replies, executions);
    if (step.status === "ask_model") {
      onStage("writing");
      replies.push(await model(step.messages));
    } else if (step.status === "run_program") {
      onStage("running");
      executions.push(await runner.run(step));
    } else if (step.status === "answered") {
      return { kind: "answer", result: toResult(step.result) };
    } else if (step.status === "declined") {
      return { kind: "declined", reason: step.reason };
    } else break;
  }
  throw new DemoError("Three programs in a row failed a check, so there is no answer to show. Try rewording the question.");
}

/** Run an example's saved program again. Needing another reply means it no longer works. */
export function replayExample(example: Example, runner: Runner, onStage: (stage: Stage) => void): Promise<Outcome> {
  let used = false;
  return answerQuestion(example.question, runner, async () => {
    if (used) throw new DemoError("The saved program didn’t run properly in this browser.");
    used = true;
    return example.code;
  }, onStage);
}

/** Browsers and servers can differ in the last digit of a decimal, never more. */
export function sameValue(left: NumericValue, right: NumericValue): boolean {
  if (typeof left === "number" || typeof right === "number") {
    return typeof left === "number" && typeof right === "number" &&
      Math.abs(left - right) <= 1e-9 * Math.max(1, Math.abs(left), Math.abs(right));
  }
  const [first, second] = [Object.entries(left), Object.entries(right)];
  return first.length === second.length &&
    first.every(([key, value], index) => second[index][0] === key && sameValue(value, second[index][1]));
}
