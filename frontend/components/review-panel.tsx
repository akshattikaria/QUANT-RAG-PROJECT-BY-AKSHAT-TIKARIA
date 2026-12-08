import type { ReviewCategory, ReviewRecord } from "@/lib/contracts";
import { Icon } from "./icon";

const categories: Record<ReviewCategory, string> = {
  lookahead_bias: "Lookahead bias",
  rolling_window: "Rolling window",
  data_leakage: "Data leakage",
  other: "Quantitative logic",
};

const decisions = {
  approved: { label: "Approved for execution", detail: "The code passed this review before the execution attempt." },
  revision_required: { label: "Rewrite requested", detail: "This version was blocked before execution." },
  error: { label: "Review unavailable", detail: "This version was not executed because review did not complete." },
};

/** Plain-text review summaries stay separate from code and the numerical answer. */
export function ReviewPanel({ reviews, failed = false }: { reviews: ReviewRecord[]; failed?: boolean }) {
  return <details className={"review-details" + (failed ? " failed-review-panel" : "")}>
    <summary><span><Icon name="shield" size={16}/>Reviewer Critique<span className="count-badge">{reviews.length}</span></span><Icon name="chevron" size={16}/></summary>
    <p className="detail-note">A separate Reviewer Agent checks the proposed calculation for lookahead bias, rolling-window mistakes, and data leakage. AI review is not a mathematical proof.</p>
    {failed && <p className="detail-note review-outcome">No result was produced. Reviews below do not imply a successful execution.</p>}
    {reviews.length === 0 ? <p className="detail-note review-empty">No reviewer assessment is available for this request.</p> :
      <ol className="review-list">{reviews.map((review) => <li className="review-card" key={review.attempt}>
        <div className="review-heading"><strong>Attempt {review.attempt}</strong><span className={"review-decision review-" + review.decision}>{decisions[review.decision].label}</span></div>
        <p className="review-critique">{review.critique}</p>
        {review.findings.length > 0 && <ul className="review-findings">{review.findings.map((finding, index) => <li key={index}><strong>{categories[finding.category]}</strong><p>{finding.message}</p></li>)}</ul>}
        <p className="review-execution">{decisions[review.decision].detail}</p>
        <p className="review-fingerprint">Reviewed code fingerprint <code>{review.code_sha256}</code></p>
      </li>)}</ol>}
  </details>;
}
