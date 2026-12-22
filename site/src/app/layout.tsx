import type { Metadata } from "next";
import { Geist_Mono } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Coscientist 1",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistMono.variable} h-full antialiased`}>
      <head>
        <link
          rel="stylesheet"
          href="https://cdn.jsdelivr.net/gh/anaclumos/sunghyun-sans@v1.2.0/dist/web/css/sunghyun-sans-dynamic-subset.min.css"
        />
        <link rel="api-catalog" href="/.well-known/api-catalog" />
        <link
          rel="describedby"
          href="/.well-known/ai-catalog.json"
          type="application/ai-catalog+json"
        />
        <script src="/mcp?webmcp-script" async />
      </head>
      <body className="min-h-full bg-background text-foreground font-sans">
        {children}
      </body>
    </html>
  );
}
