"use client";

import { useEffect, useRef, useState, type DragEvent } from "react";
import { parseUploadResult, type UploadResult } from "@/lib/contracts";
import { Icon } from "./icon";

const MAX_FILE_BYTES = 4 * 1024 * 1024;

/** A file is announced as ready only after the backend publishes its new index. */
export function UploadPanel({ disabled, onBusyChange, onUploaded, onAsk }: {
  disabled: boolean; onBusyChange: (busy: boolean) => void;
  onUploaded: (result: UploadResult) => void; onAsk: (name: string) => void;
}) {
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [filename, setFilename] = useState("");
  const [error, setError] = useState("");
  const [completed, setCompleted] = useState<UploadResult | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const request = useRef<AbortController | null>(null);
  const dragDepth = useRef(0);

  useEffect(() => () => { request.current?.abort(); }, []);

  async function upload(files: FileList | File[]) {
    if (disabled || request.current) return;
    setError(""); setCompleted(null);
    if (files.length !== 1) { setError("Choose one spreadsheet at a time."); return; }
    const file = files[0];
    if (!/\.(csv|xlsx|xls)$/i.test(file.name)) {
      setError("Choose a CSV or Excel file (.csv, .xlsx, or .xls)."); return;
    }
    if (file.size === 0) { setError("This file is empty. Choose a file containing your financial data."); return; }
    if (file.size > MAX_FILE_BYTES) { setError("This file is too large. Choose a file up to 4 MiB."); return; }
    const controller = new AbortController();
    request.current = controller;
    setUploading(true); onBusyChange(true); setFilename(file.name);
    const form = new FormData();
    form.append("file", file);
    try {
      const response = await fetch("/api/uploads", { method: "POST", body: form, signal: controller.signal });
      const payload: unknown = await response.json();
      if (!response.ok) {
        const message = typeof payload === "object" && payload !== null && "error" in payload &&
          typeof payload.error === "object" && payload.error !== null && "message" in payload.error &&
          typeof payload.error.message === "string" ? payload.error.message.slice(0, 700) :
          "We couldn’t prepare this file. Check the format and try again.";
        throw new Error(message);
      }
      const result = parseUploadResult(payload);
      if (!controller.signal.aborted) {
        setCompleted(result); onUploaded(result);
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure instanceof Error ? failure.message : "Your file could not be uploaded. Please try again.");
    } finally {
      request.current = null;
      if (!controller.signal.aborted) { setUploading(false); onBusyChange(false); }
      if (input.current) input.current.value = "";
    }
  }

  function dropped(event: DragEvent<HTMLDivElement>) {
    event.preventDefault(); dragDepth.current = 0; setDragging(false);
    if (!disabled && !uploading) void upload(event.dataTransfer.files);
  }

  return <section className="upload-section" aria-labelledby="upload-heading">
    <div className="or-divider"><span>or bring your own numbers</span></div>
    <div className={"dropzone" + (dragging ? " dropzone-active" : "") + (uploading ? " dropzone-busy" : "")}
      onDragEnter={(event) => { event.preventDefault(); dragDepth.current++; if (!disabled && !uploading) setDragging(true); }}
      onDragOver={(event) => { event.preventDefault(); event.dataTransfer.dropEffect = disabled || uploading ? "none" : "copy"; }}
      onDragLeave={(event) => { event.preventDefault(); dragDepth.current--; if (dragDepth.current <= 0) setDragging(false); }}
      onDrop={dropped}>
      <div className="upload-symbol">{uploading ? <span className="button-spinner"/> : <Icon name="upload" size={24}/>}</div>
      <div className="upload-copy">
        <h2 id="upload-heading">{uploading ? "Preparing your file…" : "Drop your spreadsheet here"}</h2>
        <p>{uploading ? filename : <>CSV or Excel · up to 4 MiB</>}</p>
      </div>
      <input ref={input} type="file" id="financial-upload" className="sr-only"
        accept=".csv,.xlsx,.xls" aria-label="Choose a financial CSV or Excel file"
        disabled={disabled || uploading}
        onChange={(event) => { if (event.target.files) void upload(event.target.files); }}/>
      <button type="button" className="browse-button" disabled={disabled || uploading}
        onClick={() => input.current?.click()}>Choose file</button>
    </div>
    {uploading && <p className="upload-status" role="status">Uploading, checking columns, and making your data searchable. Please keep this page open.</p>}
    {error && <div className="inline-error" role="alert"><Icon name="info" size={17}/><p>{error}</p></div>}
    {completed && <div className="upload-success" role="status">
      <Icon name="check" size={18}/>
      <div><strong>{completed.dataset.display_name}</strong><p>{completed.dataset.rows.toLocaleString("en-US")} rows ready to explore.</p>
        {completed.warnings.map((warning) => <p key={warning} className="upload-warning">{warning}</p>)}
        <details className="column-details"><summary>How we read your columns<Icon name="chevron" size={13}/></summary>
          <ul>{completed.columns.map((column) => <li key={column.name}>
            <span>{column.name}</span><em>{column.type}</em>{column.note && <small>{column.note}</small>}
          </li>)}</ul>
        </details>
      </div>
      <button type="button" disabled={disabled || uploading} onClick={() => onAsk(completed.dataset.display_name ?? "my uploaded file")}>
        Ask about this file<Icon name="arrow" size={14}/>
      </button>
    </div>}
    <p className="upload-note">Uploaded files are shared within this workspace. Upload only data you’re authorized to use.</p>
  </section>;
}
