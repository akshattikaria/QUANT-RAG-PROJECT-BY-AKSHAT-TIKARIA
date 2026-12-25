import { readFileSync } from "node:fs";
import { join } from "node:path";

import { DemoWorkspace } from "@/components/demo-workspace";
import type { Example } from "@/lib/demo/ask";

/** Read at build time, so the examples appear as soon as the page opens. */
export default function DemoPage() {
  const recorded = JSON.parse(readFileSync(join(process.cwd(), "public/demo/examples.json"), "utf8")) as { model: string; recorded_on: string; examples: Example[] };
  const recordedOn = new Date(recorded.recorded_on + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
  return <DemoWorkspace examples={recorded.examples} model={recorded.model} recordedOn={recordedOn} basePath={process.env.QUANT_RAG_DEMO_BASE_PATH ?? ""}/>;
}
