/** Runtime contracts shared by the server relay and the interactive workspace. */
export type NumericValue = number | NumericValue[] | { [key: string]: NumericValue };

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

export interface UploadResult {
  dataset: Dataset;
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

export function parseAnalysisResult(value: unknown): AnalysisResult {
  if (
    !object(value) || !text(value.request_id, 128) || !text(value.query, 8_000) ||
    !text(value.answer, 2_000) || !numeric(value.value) || !text(value.unit, 100) ||
    !isoDate(value.as_of) || !Number.isInteger(value.attempts) ||
    (value.attempts as number) < 1 || (value.attempts as number) > 10 ||
    !text(value.code, 32_000) || !Array.isArray(value.sources) ||
    value.sources.length < 1 || value.sources.length > 128 || !value.sources.every(object)
  ) throw new Error("Invalid analysis response");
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
  return { dataset, warnings: value.warnings as string[], ready: true };
}

/** Flatten numerical output into stable, legible rows without discarding nesting. */
export function numericRows(value: NumericValue, path = "Result"): { label: string; value: number }[] {
  if (typeof value === "number") return [{ label: path, value }];
  return Object.entries(value).flatMap(([key, item]) => numericRows(item, path === "Result" ? key : `${path} / ${key}`));
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat("en-US", { maximumSignificantDigits: 12 }).format(value);
}
