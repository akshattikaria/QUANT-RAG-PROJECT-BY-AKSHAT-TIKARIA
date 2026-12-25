"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { answerQuestion, replayExample, sameValue, toResult, type Example, type Outcome, type Stage } from "@/lib/demo/ask";
import { BrowserRunner } from "@/lib/demo/browser-runner";
import { askGemini, DemoError } from "@/lib/demo/gemini";
import { BrandMark, Icon } from "./icon";
import { QueryComposer } from "./query-composer";
import { ResultPanel } from "./result-panel";

const REPOSITORY = "https://github.com/akshattikaria/QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA";
const STAGES: Record<Stage, [string, string]> = {
  loading: ["Loading Python into your browser…", "About 23 MB, the first time only."],
  writing: ["Gemini is writing a program…", "It is sent the column names, not the table."],
  running: ["Running the program…", "On the demo’s files, inside your browser."],
};
const FILES = [
  { name: "coffee-shop-sales.csv", title: "Coffee shop sales", detail: "918 rows · July to November 2026 · product, units sold, price and cost", source: "Invented for this demo" },
  { name: "exchange-rates.csv", title: "Euro exchange rates", detail: "256 days to 18 December 2026 · US dollars, pounds, rupees and yen", source: "European Central Bank" },
];

type Shown = { outcome: Outcome; example: Example | null };
type Replay = { seconds: number; same: boolean } | null;

function saved(example: Example): Outcome {
  return example.result ? { kind: "answer", result: toResult(example.result) } : { kind: "declined", reason: example.declined ?? "" };
}

function matches(example: Example, outcome: Outcome): boolean {
  const recorded = saved(example);
  if (recorded.kind === "answer" && outcome.kind === "answer") return sameValue(recorded.result.value, outcome.result.value);
  return recorded.kind === outcome.kind;
}

export function DemoWorkspace({ examples, model, recordedOn, basePath }: {
  examples: Example[]; model: string; recordedOn: string; basePath: string;
}) {
  const [query, setQuery] = useState("");
  const [key, setKey] = useState("");
  const [keyOpen, setKeyOpen] = useState(false);
  const [stage, setStage] = useState<Stage | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [shown, setShown] = useState<Shown | null>(null);
  const [replay, setReplay] = useState<Replay>(null);
  const [error, setError] = useState("");
  // Show progress and problems beside the button that was pressed.
  const [near, setNear] = useState<"question" | "result">("question");
  const active = useRef<AbortController | null>(null);
  const keyInput = useRef<HTMLInputElement>(null);
  const resultAnchor = useRef<HTMLDivElement>(null);
  const runner = useMemo(() => new BrowserRunner(basePath + "/demo/worker.js"), [basePath]);
  const busy = stage !== null;

  useEffect(() => () => { active.current?.abort(); runner.stop(); }, [runner]);
  useEffect(() => {
    if (!busy) return;
    const started = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  function show(next: Shown) {
    setShown(next);
    requestAnimationFrame(() => resultAnchor.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
  }

  function openExample(example: Example) {
    setQuery(example.question); setError(""); setReplay(null);
    show({ outcome: saved(example), example });
  }

  async function work(task: (signal: AbortSignal) => Promise<void>) {
    if (active.current) return;
    const controller = new AbortController();
    active.current = controller;
    setElapsed(0); setError(""); setReplay(null); setStage("loading");
    try {
      await task(controller.signal);
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure instanceof DemoError ? failure.message : "Something went wrong in this browser. Please try again.");
    } finally {
      active.current = null;
      if (!controller.signal.aborted) setStage(null);
    }
  }

  function runAgain(example: Example) {
    setNear("result");
    void work(async (signal) => {
      await runner.load();
      const started = performance.now();
      const outcome = await replayExample(example, runner, setStage);
      if (signal.aborted) return;
      setShown({ outcome, example });
      setReplay({ seconds: (performance.now() - started) / 1000, same: matches(example, outcome) });
    });
  }

  function ask() {
    const question = query.trim();
    const example = examples.find((item) => item.question === question);
    setNear("question");
    if (example) return openExample(example);
    if (!key.trim()) {
      setKeyOpen(true);
      setError("Add your own Gemini key to ask a new question, or pick an example. Examples need no key.");
      requestAnimationFrame(() => keyInput.current?.focus());
      return;
    }
    void work(async (signal) => {
      setShown(null);
      const outcome = await answerQuestion(question, runner, (messages) => askGemini(model, key.trim(), messages, signal), setStage);
      if (!signal.aborted) show({ outcome, example: null });
    });
  }

  const outcome = shown?.outcome;
  const status = <>
    {stage && <div className="progress-panel" role="status" aria-live="polite"><span className="button-spinner"/><div><strong>{STAGES[stage][0]}</strong><p>{STAGES[stage][1]}</p></div><span className="elapsed" aria-hidden="true">{elapsed}s</span></div>}
    {error && <div className="error-panel" role="alert"><Icon name="info" size={20}/><div><p>{error}</p></div></div>}
  </>;
  return <div className="min-h-screen flex flex-col">
    <a className="skip-link" href="#main-content">Skip to the demo</a>
    <header className="site-header">
      <span className="wordmark"><BrandMark/><span>quant<span className="wordmark-dash">—</span>rag</span></span>
      <nav className="header-links" aria-label="Demo navigation"><a href={REPOSITORY}>Code on GitHub</a><span className="private-label"><Icon name="shield" size={14}/><span>Runs in your browser</span></span></nav>
    </header>
    <main id="main-content" className="search-page">
      <div className={"search-heading" + (shown ? " search-heading-compact" : "")}>
        <span className="eyebrow"><span/>LIVE DEMO</span>
        <h1>Your numbers.<br/><span>A clear answer.</span></h1>
        <p>AI writes a short program, and the program does the maths.<br className="mobile-only"/> Open any answer to see how it was calculated.</p>
      </div>

      <section className="demo-examples" aria-labelledby="examples-heading">
        <h2 id="examples-heading">Try an example <span>No key needed</span></h2>
        <ul>{examples.map((example) => <li key={example.label}><button type="button" disabled={busy} aria-pressed={shown?.example === example} onClick={() => openExample(example)}><strong>{example.label}</strong><span>{example.question}</span></button></li>)}</ul>
      </section>

      <h2 className="demo-own">Or ask your own question</h2>
      <QueryComposer query={query} onChange={setQuery} onSubmit={ask} busy={busy} disabled={busy} showStarters={false}/>
      <details className="data-details demo-key" open={keyOpen} onToggle={(event) => setKeyOpen(event.currentTarget.open)}>
        <summary><span><Icon name="shield" size={16}/>Your Gemini key</span><span className="details-hint">{key.trim() ? "Added for this visit" : "Needed for your own questions"}<Icon name="chevron" size={15}/></span></summary>
        <div className="data-content">
          <label htmlFor="gemini-key">Paste a key from <a href="https://aistudio.google.com/apikey" target="_blank" rel="noreferrer">Google AI Studio</a></label>
          <div className="demo-key-row"><input ref={keyInput} id="gemini-key" type="password" value={key} disabled={busy} autoComplete="off" autoCapitalize="off" spellCheck={false} maxLength={200} data-1p-ignore data-lpignore="true" onChange={(event) => setKey(event.target.value)}/>{key && <button type="button" className="browse-button" disabled={busy} onClick={() => setKey("")}>Forget key</button>}</div>
          <p>Your key goes from your browser straight to Google. It isn’t saved, and closing or refreshing this page forgets it. Each question uses one to three requests from your Google allowance.</p>
        </div>
      </details>

      {near === "question" && status}

      <div ref={resultAnchor} className="result-anchor" aria-live="polite">
        {outcome?.kind === "answer" && <ResultPanel key={outcome.result.request_id} result={outcome.result} codeNote="This program did the calculation. In this demo, programs run inside your own browser after passing a safety check."/>}
        {outcome?.kind === "declined" && <div className="error-panel"><Icon name="info" size={20}/><div><strong>This data can’t answer that.</strong><p>{outcome.reason}</p></div></div>}
        {shown?.example && <div className="demo-replay">
          <p>{replay ? replay.same
            ? <><Icon name="check" size={14}/>Your browser just ran the program in {replay.seconds < 0.1 ? "under 0.1" : replay.seconds.toFixed(1)}s and got the same result.</>
            : <><Icon name="info" size={14}/>Your browser ran the program and got a different result from the saved one.</>
            : <>Saved answer. {model} wrote the program on {recordedOn}.</>}</p>
          <button type="button" className="browse-button" disabled={busy} onClick={() => { if (shown.example) runAgain(shown.example); }}>{replay ? "Run it again" : "Run the program now"}</button>
        </div>}
      </div>
      {near === "result" && status}

      <section className="demo-files" aria-labelledby="files-heading">
        <h2 id="files-heading">What you can ask about</h2>
        <ul className="dataset-list">{FILES.map((file) => <li key={file.name}><span className="dataset-icon"><Icon name="file" size={18}/></span><div><strong>{file.title}</strong><p>{file.detail}</p></div><a className="dataset-kind" href={basePath + "/demo/data/" + file.name} download>Download</a><span className="dataset-kind">{file.source}</span></li>)}</ul>
        <p>The full app also reads your own CSV and Excel files. This demo leaves that out and uses these two.</p>
      </section>
    </main>
    <footer className="site-footer"><span><span className="tiny-square"/>PORTFOLIO PROJECT BY AKSHAT TIKARIA</span><p>Answers can be wrong, so check the code. Not financial advice.</p></footer>
  </div>;
}
