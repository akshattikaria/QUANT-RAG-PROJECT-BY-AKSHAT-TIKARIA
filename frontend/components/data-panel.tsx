import type { Dataset } from "@/lib/contracts";
import { Icon } from "./icon";

export function DataPanel({ datasets, loading, onRefresh, error }: {
  datasets: Dataset[]; loading: boolean; onRefresh: () => void; error: string;
}) {
  return <details className="data-details" id="your-data">
    <summary><span><Icon name="database" size={16}/>Your data{datasets.length > 0 && <span className="count-badge">{datasets.length}</span>}</span><span className="details-hint">{loading ? "Checking…" : datasets.length > 0 ? "Ready to explore" : "Add a file to get started"}<Icon name="chevron" size={15}/></span></summary>
    <div className="data-content">
      <div className="data-intro"><p>Ask questions about these files and available market data.</p><button type="button" className="text-button" disabled={loading} onClick={onRefresh}><Icon name="refresh" size={14} className={loading ? "animate-spin" : ""}/>Refresh</button></div>
      {loading && <p className="muted" role="status">Checking available data…</p>}
      {!loading && datasets.length === 0 && <p className="data-empty">No data is available yet. Upload a financial CSV or Excel file to get started. Market data appears here once your workspace operator connects it.</p>}
      {!loading && error && <p className="data-error">{error}</p>}
      <ul className="dataset-list">{datasets.map((item) => <li key={item.filename}>
        <span className="dataset-icon"><Icon name="file" size={18}/></span>
        <div><strong>{item.display_name ?? item.ticker + (item.kind === "prices" ? " price history" : " financials")}</strong>
          <p>{item.rows.toLocaleString("en-US")} rows{item.date_end ? " · Through " + item.date_end : ""}</p></div>
        <span className="dataset-kind">{item.kind === "custom" ? "Uploaded" : "Yahoo Finance"}</span>
      </li>)}</ul>
    </div>
  </details>;
}
