import type { Metadata } from "next";
import "./globals.css";

const base = process.env.QUANT_RAG_DEMO_BASE_PATH ?? "";
// The page holds the visitor's key, so it may only talk to its own site and to Gemini.
const POLICY = [
  "default-src 'self'", "script-src 'self' 'unsafe-inline'", "style-src 'self' 'unsafe-inline'", "img-src 'self' data:",
  "connect-src 'self' https://generativelanguage.googleapis.com", "worker-src 'self'", "object-src 'none'", "base-uri 'none'", "form-action 'none'",
].join("; ");

export const metadata: Metadata = {
  title: "Quant-RAG demo — ask a spreadsheet, check the maths",
  description: "Ask a question in plain English. AI writes a short program, the program calculates the answer in your browser, and you can open it to check.",
  icons: { icon: base + "/icon.svg" },
};

export default function DemoLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><head><meta httpEquiv="Content-Security-Policy" content={POLICY}/><meta name="referrer" content="no-referrer"/></head><body>{children}</body></html>;
}
