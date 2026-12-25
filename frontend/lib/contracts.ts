/** Runtime contracts shared by the server relay and the interactive workspace. */
export type NumericValue = number | NumericValue[] | { [key: string]: NumericValue };

export type ReviewCategory = "lookahead_bias" | "rolling_window" | "data_leakage" | "other";
export interface ReviewFinding {
  category: ReviewCategory;
  message: string;
}

export interface ReviewRecord {
  attempt: number;
  code_sha256: string;
  decision: "approved" | "revision_required" | "error";
  critique: string;
  findings: ReviewFinding[];
}

export interface AnalysisResult {
  request_id: string;
  query: string;
  answer: string;
  value: NumericValue;
  unit: string;
  as_of: string;
  attempts: number;
  code: string;
  sources: Record<string, unknown>[];
  reviews: ReviewRecord[];
}

export interface Dataset {
  ticker: string;
  kind: "prices" | "financials" | "custom";
  filename: string;
  rows: number;
  date_start: string | null;
  date_end: string | null;
  fetched_at: string | null;
  display_name?: string;
  upload_id?: string;
}

export interface DatasetResponse {
  datasets: Dataset[];
  ready: boolean;
}

export interface ColumnReading {
  name: string;
  type: "number" | "percent" | "date" | "yes/no" | "text";
  note: string | null;
}

export interface UploadResult {
  dataset: Dataset;
  columns: ColumnReading[];
  warnings: string[];
  ready: true;
}

function object(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function text(value: unknown, max: number): value is string {
  return typeof value === "string" && value.trim().length > 0 && value.length <= max;
}

function numeric(value: unknown, depth = 0): value is NumericValue {
  if (depth > 12) return false;
  if (typeof value === "number") return Number.isFinite(value);
  if (Array.isArray(value)) return value.length > 0 && value.every((item) => numeric(item, depth + 1));
  if (object(value)) {
    const entries = Object.entries(value);
    return entries.length > 0 && entries.every(([key, item]) => key.length > 0 && numeric(item, depth + 1));
  }
  return false;
}

function isoDate(value: unknown): value is string {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const date = new Date(`${value}T00:00:00Z`);
  return Number.isFinite(date.getTime()) && date.toISOString().slice(0, 10) === value;
}

/** Validate bounded, ordered review records and discard all non-contract fields. */
export function parseReviews(value: unknown, maximumAttempt = 10): ReviewRecord[] {
  if (!Number.isInteger(maximumAttempt) || maximumAttempt < 1 || maximumAttempt > 10 ||
      !Array.isArray(value) || value.length > 10) throw new Error("Invalid reviewer audit");
  let previousAttempt = 0;
  let previousWasError = false;
  return value.map((item: unknown): ReviewRecord => {
    if (previousWasError || !object(item) || !Number.isInteger(item.attempt) ||
        (item.attempt as number) <= previousAttempt || (item.attempt as number) > maximumAttempt ||
        typeof item.code_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(item.code_sha256) ||
        typeof item.decision !== "string" || !["approved", "revision_required", "error"].includes(item.decision) ||
        !text(item.critique, 2000) || !Array.isArray(item.findings) || item.findings.length > 8 ||
        (item.decision === "revision_required" ? item.findings.length === 0 : item.findings.length !== 0)) {
      throw new Error("Invalid reviewer audit");
    }
    previousAttempt = item.attempt as number;
    previousWasError = item.decision === "error";
    const findings = item.findings.map((finding: unknown): ReviewFinding => {
      if (!object(finding) || typeof finding.category !== "string" ||
          !["lookahead_bias", "rolling_window", "data_leakage", "other"].includes(finding.category) ||
          !text(finding.message, 1500)) throw new Error("Invalid reviewer audit");
      return { category: finding.category as ReviewCategory, message: finding.message };
    });
    return {
      attempt: item.attempt as number,
      code_sha256: item.code_sha256,
      decision: item.decision as ReviewRecord["decision"],
      critique: item.critique,
      findings,
    };
  });
}

/** Pre-analysis failures may have no review; never infer approval from absence. */
export function parseFailureReviews(value: unknown): ReviewRecord[] {
  if (!object(value)) throw new Error("Invalid analysis failure response");
  return "reviews" in value ? parseReviews(value.reviews) : [];
}

/** Read the explanation for a declined question, or null for other failures. */
export function parseDeclineReason(value: unknown): string | null {
  if (!object(value) || !object(value.error) || value.error.code !== "analysis_declined") return null;
  if (!text(value.error.message, 500)) throw new Error("Invalid decline reason");
  return value.error.message;
}

export function parseAnalysisResult(value: unknown): AnalysisResult {
  if (
    !object(value) || !text(value.request_id, 128) || !text(value.query, 8_000) ||
    !text(value.answer, 2_000) || !numeric(value.value) || !text(value.unit, 100) ||
    !isoDate(value.as_of) || !Number.isInteger(value.attempts) ||
    (value.attempts as number) < 1 || (value.attempts as number) > 10 ||
    !text(value.code, 32_000) || !Array.isArray(value.sources) ||
    value.sources.length < 1 || value.sources.length > 128 || !value.sources.every(object)
  ) throw new Error("Invalid analysis response");
  let reviews: ReviewRecord[];
  try {
    reviews = parseReviews(value.reviews, value.attempts as number);
    // The reviewer is optional: an empty list means no review ran, never an approval.
    const last = reviews.at(-1);
    if (last && (last.attempt !== value.attempts || last.decision !== "approved" ||
        reviews.some((review) => review.decision === "error"))) throw new Error("Missing approval");
  } catch {
    throw new Error("Invalid analysis response: missing or invalid reviewer approval");
  }
  // Construct the public contract explicitly instead of forwarding extra fields.
  return {
    request_id: value.request_id,
    query: value.query,
    answer: value.answer,
    value: value.value,
    unit: value.unit,
    as_of: value.as_of,
    attempts: value.attempts as number,
    code: value.code,
    sources: value.sources,
    reviews,
  };
}

export function parseDatasets(value: unknown): DatasetResponse {
  if (!object(value) || typeof value.ready !== "boolean" || !Array.isArray(value.datasets) || value.datasets.length > 128) {
    throw new Error("Invalid dataset response");
  }
  const datasets = value.datasets.map((item: unknown): Dataset => {
    if (
      !object(item) || !text(item.ticker, 15) || !text(item.filename, 256) ||
      !["prices", "financials", "custom"].includes(String(item.kind)) || !Number.isInteger(item.rows) ||
      (item.rows as number) < 1 ||
      (item.date_start != null && !isoDate(item.date_start)) ||
      (item.date_end != null && !isoDate(item.date_end)) ||
      (item.fetched_at != null && (typeof item.fetched_at !== "string" || !Number.isFinite(Date.parse(item.fetched_at)))) ||
      (item.display_name != null && !text(item.display_name, 256)) ||
      (item.upload_id != null && !text(item.upload_id, 128))
    ) throw new Error("Invalid dataset response");
    return {
      ticker: item.ticker,
      filename: item.filename,
      kind: item.kind as Dataset["kind"],
      rows: item.rows as number,
      date_start: (item.date_start as string | null) ?? null,
      date_end: (item.date_end as string | null) ?? null,
      fetched_at: (item.fetched_at as string | null) ?? null,
      ...(typeof item.display_name === "string" ? { display_name: item.display_name } : {}),
      ...(typeof item.upload_id === "string" ? { upload_id: item.upload_id } : {}),
    };
  });
  return { datasets, ready: value.ready };
}

function parseColumns(value: unknown): ColumnReading[] {
  if (!Array.isArray(value) || value.length < 1 || value.length > 128) throw new Error("Invalid upload response");
  return value.map((item: unknown): ColumnReading => {
    if (!object(item) || !text(item.name, 256) ||
        !["number", "percent", "date", "yes/no", "text"].includes(String(item.type)) ||
        (item.note != null && !text(item.note, 500))) throw new Error("Invalid upload response");
    return { name: item.name, type: item.type as ColumnReading["type"], note: (item.note as string | null) ?? null };
  });
}

/** Read the backend's safe explanation for a rejected file, or null for anything else. */
export function parseUploadRejection(value: unknown): string | null {
  if (!object(value) || !object(value.error) || value.error.code !== "invalid_upload") return null;
  return text(value.error.message, 700) ? value.error.message : null;
}

/** Uploaded files become queryable only after conversion and indexing succeeds. */
export function parseUploadResult(value: unknown): UploadResult {
  if (!object(value) || value.ready !== true || !Array.isArray(value.warnings) ||
      value.warnings.length > 20 || !value.warnings.every((warning) => text(warning, 1000))) {
    throw new Error("Invalid upload response");
  }
  const dataset = parseDatasets({ datasets: [value.dataset], ready: true }).datasets[0];
  if (dataset.kind !== "custom" || !dataset.display_name || !dataset.upload_id) {
    throw new Error("Invalid upload response");
  }
  return { dataset, columns: parseColumns(value.columns), warnings: value.warnings as string[], ready: true };
}

/** Flatten numerical output into stable, legible rows without discarding nesting. */
export function numericRows(value: NumericValue, path = "Result"): { label: string; value: number }[] {
  if (typeof value === "number") return [{ label: path, value }];
  return Object.entries(value).flatMap(([key, item]) => numericRows(item, path === "Result" ? key : `${path} / ${key}`));
}

/** Round for display only: money and percentages to 2 decimals, anything else to at most 4. */
export function formatNumber(value: number, unit = ""): string {
  // A tiny value keeps three digits, so that it never appears as zero.
  if (value !== 0 && Math.abs(value) < 0.01) {
    return new Intl.NumberFormat("en-US", { maximumSignificantDigits: 3 }).format(value);
  }
  const money = /^[A-Z]{3}$|[$€£₹¥]|^currency not stated$/.test(unit.trim());
  const percent = /%|percent/i.test(unit);
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: money && !Number.isInteger(value) ? 2 : 0,
    maximumFractionDigits: money || percent ? 2 : 4,
  }).format(value);
}
