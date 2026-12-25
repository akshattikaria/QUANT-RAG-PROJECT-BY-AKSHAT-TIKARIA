"use client";

import { useState } from "react";
import { formatNumber, numericRows, type AnalysisResult } from "@/lib/contracts";
import { Icon } from "./icon";
import { ReviewPanel } from "./review-panel";

function download(result: AnalysisResult) {
  const blob = new Blob([JSON.stringify(result, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "quant-rag-" + result.as_of + "-" + result.request_id.replace(/[^a-z0-9-]/gi, "").slice(0, 12) + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const CODE_NOTE = "This is the successful calculation returned by the service. Displayed as text; never run in your browser.";

export function ResultPanel({ result, codeNote = CODE_NOTE }: { result: AnalysisResult; codeNote?: string }) {
  const [copyState, setCopyState] = useState("");
  const rows = numericRows(result.value);

  async function copyCode() {
    try { await navigator.clipboard.writeText(result.code); setCopyState("Copied"); }
    catch { setCopyState("Select the code to copy it manually."); }
    setTimeout(() => setCopyState(""), 3000);
  }

  return <section className="result-panel" aria-labelledby="result-heading">
    <div className="result-topline"><h2 id="result-heading"><span className="answer-check"><Icon name="check" size={14}/></span>Your answer</h2><button type="button" className="text-button save-button" onClick={() => download(result)}><Icon name="download" size={15}/><span>Save result</span></button></div>
    <p className="result-question">{result.query}</p>
    {typeof result.value === "number" ? <div className="answer-value"><strong title={String(result.value)}>{formatNumber(result.value, result.unit)}</strong><span>{result.unit}</span></div> :
      <div className="numeric-table"><table><thead><tr><th scope="col">Measure</th><th scope="col">Value <span>({result.unit})</span></th></tr></thead><tbody>{rows.map((row) => <tr key={row.label}><th scope="row">{row.label}</th><td title={String(row.value)}>{formatNumber(row.value, result.unit)}</td></tr>)}</tbody></table></div>}
    <p className="result-answer">{result.answer}</p>
    <div className="result-meta"><span><Icon name="clock" size={14}/>As of {result.as_of}</span><span><Icon name="check" size={14}/>Calculated from your data</span></div>
    <div className="answer-details">
      <details className="code-details"><summary><span><Icon name="code" size={16}/>View Code</span><Icon name="chevron" size={16}/></summary>
        <div className="code-toolbar"><span>Python calculation · {result.attempts} {result.attempts === 1 ? "attempt" : "attempts"}</span><button type="button" className="text-button" onClick={copyCode}><Icon name="copy" size={14}/>Copy code</button></div>
        <p className="copy-message" aria-live="polite">{copyState}</p>
        <pre className="code-block" tabIndex={0}><code>{result.code}</code></pre>
        <p className="detail-note">{codeNote}</p>
      </details>
      <ReviewPanel reviews={result.reviews}/>
      <details className="source-details"><summary><span><Icon name="database" size={16}/>Sources & details<span className="count-badge">{result.sources.length}</span></span><Icon name="chevron" size={16}/></summary>
        <p className="detail-note">These source descriptions were supplied to the calculation. A listed file may not have contributed to the final result.</p>
        <div className="source-grid">{result.sources.map((source, index) => <article className="source-card" key={String(source.file ?? "source") + index}><strong>{String(source.display_name ?? source.ticker ?? "Source")}</strong><span className="source-kind">{source.kind === "custom" ? "Uploaded file" : String(source.kind ?? "Dataset")}</span>
          <dl>{[["Rows", source.rows], ["Dates", source.date_start && source.date_end ? String(source.date_start) + " — " + String(source.date_end) : null], ["Added / fetched", source.fetched_at]].filter(([, value]) => value !== undefined && value !== null).map(([label, value]) => <div key={String(label)}><dt>{String(label)}</dt><dd>{String(value)}</dd></div>)}</dl>
          <code className="source-filename">{String(source.file ?? source.filename ?? "Dataset")}</code>
          {typeof source.sha256 === "string" && <div className="source-hash">File checksum<code>{source.sha256}</code></div>}
        </article>)}</div>
        <p className="detail-note">Numbers are rounded for display. Save the result for the exact values and full source details.</p>
        <p className="request-id">Request: {result.request_id}</p>
      </details>
    </div>
  </section>;
}
