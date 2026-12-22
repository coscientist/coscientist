import type { Metadata } from "next";
import { Geist_Mono } from "next/font/google";
import localFont from "next/font/local";
import "katex/dist/katex.min.css";
import "./globals.css";

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

const siteSans = localFont({
  variable: "--font-site-sans",
  src: [
    { path: "./fonts/site-sans-400.woff2", weight: "400", style: "normal" },
    { path: "./fonts/site-sans-500.woff2", weight: "500", style: "normal" },
  ],
});

export const metadata: Metadata = {
  title: "Coscientist 1",
  description:
    "Coscientist 1 proves or disproves statements in mathematical analysis, with every result checked by Lean 4.36.0. Live training telemetry and held-out benchmark results.",
};

/** Runs before first paint, so a dark visitor never sees a light flash. */
const themeScript = `try{var t=localStorage.getItem("theme");if(t==="dark"||(!t&&matchMedia("(prefers-color-scheme: dark)").matches))document.documentElement.classList.add("dark")}catch(e){}`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistMono.variable} ${siteSans.variable} h-full antialiased`}
      suppressHydrationWarning
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
        <link rel="api-catalog" href="/.well-known/api-catalog" />
        <link
          rel="describedby"
          href="/.well-known/ai-catalog.json"
          type="application/ai-catalog+json"
        />
        <script src="/mcp?webmcp-script" async />
      </head>
      <body className="min-h-full font-sans">{children}</body>
    </html>
  );
}
