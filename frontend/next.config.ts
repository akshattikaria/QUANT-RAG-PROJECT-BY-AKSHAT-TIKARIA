import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  poweredByHeader: false,
  async headers() {
    return [{
      source: "/:path*",
      headers: [
        { key: "X-Content-Type-Options", value: "nosniff" },
        { key: "X-Frame-Options", value: "DENY" },
        { key: "Referrer-Policy", value: "same-origin" },
        { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
      ],
    }];
  },
};

// `make demo` builds the public demo instead: a static site made only of the *.demo.tsx
// pages. The private workspace, its server routes and its sign-in are not part of it.
const demoConfig: NextConfig = {
  output: "export",
  pageExtensions: ["demo.tsx"],
  basePath: process.env.QUANT_RAG_DEMO_BASE_PATH || undefined,
};

export default process.env.QUANT_RAG_DEMO === "1" ? demoConfig : nextConfig;
