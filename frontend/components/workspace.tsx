"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { parseAnalysisResult, parseDatasets, parseFailureReviews, type AnalysisResult, type Dataset, type ReviewRecord, type UploadResult } from "@/lib/contracts";
import { DataPanel } from "./data-panel";
import { BrandMark, Icon } from "./icon";
import { QueryComposer } from "./query-composer";
import { ResultPanel } from "./result-panel";
import { ReviewPanel } from "./review-panel";
import { UploadPanel } from "./upload-panel";

function publicMessage(payload: unknown, fallback: string): string {
  if (typeof payload === "object" && payload !== null && "error" in payload) {
    const error = payload.error;
    if (typeof error === "object" && error !== null && "message" in error && typeof error.message === "string") return error.message.slice(0, 700);
  }
  return fallback;
}

export function Workspace() {
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [history, setHistory] = useState<AnalysisResult[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataLoading, setDataLoading] = useState(true);
  const [dataError, setDataError] = useState("");
  const [error, setError] = useState("");
  const [failureReviews, setFailureReviews] = useState<ReviewRecord[]>([]);
  const [elapsed, setElapsed] = useState(0);
  const active = useRef<AbortController | null>(null);
  const dataRequest = useRef<AbortController | null>(null);
  const resultAnchor = useRef<HTMLDivElement>(null);
  const disabled = busy || uploading;

  const refreshData = useCallback(async () => {
    dataRequest.current?.abort();
    const controller = new AbortController();
    dataRequest.current = controller;
    try {
      const response = await fetch("/api/datasets", { signal: controller.signal, cache: "no-store" });
      const payload: unknown = await response.json();
      if (!response.ok) throw new Error(publicMessage(payload, "The data connection is not ready yet."));
      const parsed = parseDatasets(payload);
      if (!controller.signal.aborted) { setDatasets(parsed.datasets); setDataError(""); }
    } catch (failure) {
      if (controller.signal.aborted) return;
      setDatasets([]); setDataError(failure instanceof Error ? failure.message : "The data connection could not be checked.");
    } finally {
      if (!controller.signal.aborted) setDataLoading(false);
    }
  }, []);

  useEffect(() => {
    let mounted = true;
    queueMicrotask(() => { if (mounted) void refreshData(); });
    return () => { mounted = false; dataRequest.current?.abort(); active.current?.abort(); };
  }, [refreshData]);

  useEffect(() => {
    if (!busy) return;
    const started = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  function askAboutFile(name: string) {
    setQuery('What are the totals for the numeric columns in "' + name + '"?');
    document.getElementById("research-question")?.focus();
  }

  function uploaded(response: UploadResult) {
    setDatasets((previous) => [...previous.filter((item) => item.filename !== response.dataset.filename), response.dataset]);
    setDataError("");
    void refreshData();
    if (!query.trim()) askAboutFile(response.dataset.display_name ?? "my uploaded file");
  }

  async function analyze() {
    if (disabled || active.current || !query.trim()) return;
    const controller = new AbortController();
    active.current = controller;
    setBusy(true); setElapsed(0); setError(""); setResult(null); setFailureReviews([]);
    try {
      const response = await fetch("/api/analyze", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query.trim() }), signal: controller.signal,
      });
      const payload: unknown = await response.json();
      if (!response.ok) {
        if (!controller.signal.aborted && response.status === 422) setFailureReviews(parseFailureReviews(payload));
        throw new Error(publicMessage(payload, "We couldn’t calculate an answer. Please try again."));
      }
      const answer = parseAnalysisResult(payload);
      if (controller.signal.aborted) return;
      setResult(answer); setHistory((previous) => [answer, ...previous].slice(0, 5));
      requestAnimationFrame(() => resultAnchor.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : "The service could not be reached. Please try again.");
    } finally {
      active.current = null;
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  function reset() {
    if (disabled) return;
    setQuery(""); setResult(null); setError(""); setFailureReviews([]);
    document.getElementById("research-question")?.focus();
  }

  return <div className="min-h-screen flex flex-col">
    <a className="skip-link" href="#main-content">Skip to search</a>
    <header className="site-header">
      <Link className="wordmark" href="/" aria-label="Quant-RAG home"><BrandMark/><span>quant<span className="wordmark-dash">—</span>rag</span></Link>
      <nav className="header-links" aria-label="Workspace navigation">
        <a href="#your-data" onClick={() => { const panel = document.getElementById("your-data"); if (panel instanceof HTMLDetailsElement) panel.open = true; }}>Your data</a>
        <span className="private-label"><Icon name="shield" size={14}/><span>Private workspace</span></span>
      </nav>
    </header>
    <main id="main-content" className="search-page">
      <div className={"search-heading" + (result ? " search-heading-compact" : "")}>
        <span className="eyebrow"><span/>FINANCIAL ANSWERS, WITHOUT THE GUESSWORK</span>
        <h1>Your numbers.<br/><span>A clear answer.</span></h1>
        <p>Ask a question. Get the calculation.<br className="mobile-only"/> Start with market data or a spreadsheet of your own.</p>
      </div>
      <QueryComposer query={query} onChange={setQuery} onSubmit={() => void analyze()} busy={busy} disabled={disabled}/>
      {busy && <div className="progress-panel" role="status" aria-live="polite"><span className="button-spinner"/><div><strong>Calculating your answer…</strong><p>Writing, reviewing, and calculating from your data.</p></div><span className="elapsed">{elapsed}s</span></div>}
      {error && <div className="error-panel" role="alert"><Icon name="info" size={20}/><div><strong>We couldn’t find a reliable answer.</strong><p>{error}</p><button type="button" className="text-button" disabled={disabled} onClick={() => void analyze()}>Try again<Icon name="arrow" size={14}/></button></div></div>}
      {error && <ReviewPanel reviews={failureReviews} failed/>}
      <div ref={resultAnchor} className="result-anchor" aria-live="polite">{result && <ResultPanel key={result.request_id} result={result}/>}</div>
      {result && <div className="new-question-row"><button type="button" className="text-button" onClick={reset} disabled={disabled}><Icon name="plus" size={15}/>Ask a new question</button></div>}
      <UploadPanel disabled={busy} onBusyChange={setUploading} onUploaded={uploaded} onAsk={askAboutFile}/>
      <DataPanel datasets={datasets} loading={dataLoading} onRefresh={() => void refreshData()} error={dataError}/>
      {history.length > 1 && <details className="history-details"><summary>Recent questions<span>This session only</span><Icon name="chevron" size={15}/></summary><ul>{history.map((item) => <li key={item.request_id}><button type="button" disabled={disabled} onClick={() => { setResult(item); setQuery(item.query); setError(""); setFailureReviews([]); }}><Icon name="clock" size={14}/>{item.query}<Icon name="arrowUp" size={14}/></button></li>)}</ul></details>}
    </main>
    <footer className="site-footer"><span><span className="tiny-square"/>REAL DATA. STRAIGHT ANSWERS.</span><p>Always review the source dates. Historical results aren’t investment advice.</p></footer>
  </div>;
}
