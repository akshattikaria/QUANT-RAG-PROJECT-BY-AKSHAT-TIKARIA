"use client";

import { useRef, type FormEvent } from "react";
import { Icon } from "./icon";

const starters = [
  { label: "AAPL moving average", question: "What is the 30-day moving average of AAPL?" },
  { label: "Compare AAPL & MSFT", question: "Compare the annualized daily return volatility of AAPL and MSFT." },
];

export function QueryComposer({ query, onChange, onSubmit, busy, disabled, showStarters = true }: {
  query: string; onChange: (query: string) => void; onSubmit: () => void;
  busy: boolean; disabled: boolean; showStarters?: boolean;
}) {
  const input = useRef<HTMLTextAreaElement>(null);
  function submit(event: FormEvent) {
    event.preventDefault();
    if (query.trim() && !disabled) onSubmit();
  }
  return <div className="search-composer">
    <form className="search-form" onSubmit={submit} aria-label="Ask a financial question">
      <Icon name="search" size={22} className="search-icon"/>
      <label className="sr-only" htmlFor="research-question">Your financial question</label>
      <textarea ref={input} id="research-question" name="query" rows={2}
        value={query} maxLength={8000} disabled={disabled}
        placeholder="Ask a question about your financial data…"
        aria-describedby="query-hint"
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            if (query.trim() && !disabled) onSubmit();
          }
        }}/>
      <button className="ask-button" type="submit" disabled={!query.trim() || disabled}
        aria-label={busy ? "Calculating your answer" : "Ask question"}>
        {busy ? <span className="button-spinner"/> : <Icon name="arrow" size={21}/>}
        <span>{busy ? "Thinking" : "Ask"}</span>
      </button>
    </form>
    <div className="search-hints" id="query-hint">
      <span>Press Enter to ask · Shift + Enter for a new line</span>
      {query.length > 7500 && <span>{query.length.toLocaleString("en-US")} / 8,000</span>}
    </div>
    {showStarters && <div className="starter-chips" aria-label="Example questions">
      <span>Try asking</span>
      {starters.map((starter) => <button type="button" key={starter.label} disabled={disabled}
        onClick={() => { onChange(starter.question); input.current?.focus(); }}>
        {starter.label}<Icon name="arrowUp" size={13}/>
      </button>)}
    </div>}
  </div>;
}
