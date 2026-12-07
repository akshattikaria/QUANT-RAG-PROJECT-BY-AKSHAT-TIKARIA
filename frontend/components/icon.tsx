import type { CSSProperties } from "react";

const paths = {
  search: "M21 21l-5.2-5.2M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0Z",
  upload: "M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6",
  chevron: "m6 9 6 6 6-6",
  arrow: "M5 12h14m-6-6 6 6-6 6",
  arrowUp: "M7 17 17 7M7 7h10v10",
  chart: "M4 19V5m0 14h16M7 14l4-5 4 3 5-7",
  database: "M20 5c0 1.66-3.58 3-8 3S4 6.66 4 5s3.58-3 8-3 8 1.34 8 3Zm0 0v14c0 1.66-3.58 3-8 3s-8-1.34-8-3V5m0 7c0 1.66 3.58 3 8 3s8-1.34 8-3",
  plus: "M12 5v14M5 12h14",
  check: "m5 12 4 4L19 6",
  code: "m8 6-6 6 6 6m8-12 6 6-6 6m-3-15-2 18",
  copy: "M9 9h12v12H9V9ZM3 15V3h12",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  clock: "M12 8v5l3 2M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z",
  file: "M14 2H5v20h14V7l-5-5Zm0 0v6h5M8 12h8m-8 4h6",
  spark: "m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5L12 3Z",
  close: "m6 6 12 12M6 18 18 6",
  refresh: "M20 7a9 9 0 1 0 1 8M20 2v6h-6",
  shield: "m12 2 8 3v6c0 5-4 8-8 11-4-3-8-6-8-11V5l8-3Zm-4 9 3 3 5-6",
  layers: "m12 2 10 6-10 6L2 8l10-6Zm-10 11 10 6 10-6M2 18l10 6 10-6",
  dot: "M12 12h.01",
  menu: "M4 6h16M4 12h16M4 18h16",
  info: "M12 11v6m0-10h.01M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0Z",
} as const;

export type IconName = keyof typeof paths;

export function Icon({ name, size = 18, className = "", style }: { name: IconName; size?: number; className?: string; style?: CSSProperties }) {
  return <svg aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" className={className} style={style}><path d={paths[name]} /></svg>;
}

export function BrandMark() {
  return <svg aria-hidden="true" width="34" height="36" viewBox="0 0 34 36" fill="none"><path d="m17 2 14 8v16l-14 8-14-8V10L17 2Z" stroke="currentColor" strokeWidth="1.8"/><path d="m3 10 14 8 14-8M17 18v16m0-16 10 14" stroke="currentColor" strokeWidth="1.8"/></svg>;
}
