import type { NextConfig } from "next";

const DISCOVERY_LINK_HEADER = [
  '<https://coscientist.app/.well-known/ai-catalog.json>; rel="describedby"; type="application/ai-catalog+json"',
  '<https://coscientist.app/.well-known/api-catalog>; rel="api-catalog"',
  '<https://coscientist.app/mcp/server-card>; rel="service-desc"; type="application/mcp-server-card+json"',
].join(", ");

const nextConfig: NextConfig = {
  outputFileTracingIncludes: {
    "/mcp": ["./public/status.json"],
  },
  async headers() {
    return [
      {
        source: "/",
        headers: [{ key: "Link", value: DISCOVERY_LINK_HEADER }],
      },
      {
        source: "/status.json",
        headers: [
          {
            key: "Cache-Control",
            value: "no-cache, max-age=0, must-revalidate",
          },
        ],
      },
    ];
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
