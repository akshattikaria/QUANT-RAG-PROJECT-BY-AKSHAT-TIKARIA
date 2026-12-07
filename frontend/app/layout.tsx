import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Quant-RAG — Your numbers. A clear answer.",
  description: "Ask a financial question or upload your spreadsheet. Get a clear numerical answer calculated from your data.",
  robots: { index: false, follow: false },
  icons: { icon: "/icon.svg" },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
