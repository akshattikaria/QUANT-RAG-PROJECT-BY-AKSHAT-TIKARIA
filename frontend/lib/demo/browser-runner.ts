import type { Execution, Program, Runner } from "./ask";
import { DemoError } from "./gemini";

const LOAD_LIMIT_MS = 180_000;
const STEP_LIMIT_MS = 60_000;
const PROGRAM_LIMIT_MS = 30_000;

class TooSlow extends Error {}

/** Own one background worker, and replace it whenever a program has to be stopped. */
export class BrowserRunner implements Runner {
  private worker: Worker | null = null;
  private loaded: Promise<void> | null = null;
  private lastId = 0;
  private readonly waiting = new Map<number, { resolve: (value: unknown) => void; reject: (reason: Error) => void }>();

  constructor(private readonly url: string) {}

  /** Start the download early, so that a first question waits less. */
  load(): Promise<void> {
    if (this.loaded) return this.loaded;
    const worker = new Worker(this.url, { type: "module" });
    this.worker = worker;
    worker.onmessage = ({ data }: MessageEvent<{ id: number; ok: boolean; value?: unknown }>) => {
      const request = this.waiting.get(data.id);
      this.waiting.delete(data.id);
      if (data.ok) request?.resolve(data.value);
      else request?.reject(new DemoError(data.id === 0 ? "Python couldn’t load in this browser. Refresh the page to try again." : "The calculation stopped unexpectedly. Please try again."));
    };
    worker.onerror = () => this.stop(new DemoError("Python couldn’t start in this browser. Try a current version of Chrome, Edge, Firefox or Safari."));
    this.loaded = this.wait(0, LOAD_LIMIT_MS).then(() => undefined, (failure: Error) => {
      this.stop(failure);
      throw failure instanceof TooSlow ? new DemoError("Loading Python took too long. Check your connection and refresh the page.") : failure;
    });
    return this.loaded;
  }

  async step(question: string, replies: string[], executions: Execution[]) {
    return await this.request({ kind: "step", question, replies, executions }, STEP_LIMIT_MS) as Awaited<ReturnType<Runner["step"]>>;
  }

  async run({ code, files, checksums }: Program): Promise<Execution> {
    try {
      return await this.request({ kind: "run", code, files, checksums }, PROGRAM_LIMIT_MS) as Execution;
    } catch (failure) {
      if (!(failure instanceof TooSlow)) throw failure;
      // Reported to the agent like any other failed program, so that it can write a faster one.
      return { success: false, output: "", error: "TimeoutError: sandbox wall-clock limit exceeded" };
    }
  }

  stop(reason: Error = new DOMException("Stopped", "AbortError")): void {
    this.worker?.terminate();
    this.worker = null;
    this.loaded = null;
    const requests = [...this.waiting.values()];
    this.waiting.clear();
    requests.forEach((request) => request.reject(reason));
  }

  private async request(request: object, limit: number): Promise<unknown> {
    await this.load();
    const id = this.lastId += 1;
    const reply = this.wait(id, limit);
    this.worker?.postMessage({ id, request });
    try {
      return await reply;
    } catch (failure) {
      if (failure instanceof TooSlow) this.stop();
      throw failure;
    }
  }

  private wait(id: number, limit: number): Promise<unknown> {
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => { this.waiting.delete(id); reject(new TooSlow()); }, limit);
      this.waiting.set(id, {
        resolve: (value) => { clearTimeout(timer); resolve(value); },
        reject: (reason) => { clearTimeout(timer); reject(reason); },
      });
    });
  }
}
