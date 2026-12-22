import { createHash } from "node:crypto";
import { SUPPORTED_PROTOCOL_VERSIONS } from "@modelcontextprotocol/server";

export const SITE_ORIGIN = "https://coscientist.app";
export const MCP_ENDPOINT_URL = `${SITE_ORIGIN}/mcp`;
export const SERVER_CARD_URL = `${MCP_ENDPOINT_URL}/server-card`;
export const AI_CATALOG_URL = `${SITE_ORIGIN}/.well-known/ai-catalog.json`;
export const API_CATALOG_URL = `${SITE_ORIGIN}/.well-known/api-catalog`;

export const MCP_SERVER_INFO = {
  name: "app.coscientist/coscientist",
  version: "1.0.0",
} as const;

export const SERVER_CARD_MEDIA_TYPE = "application/mcp-server-card+json";
export const AI_CATALOG_MEDIA_TYPE = "application/ai-catalog+json";
export const API_CATALOG_MEDIA_TYPE = "application/linkset+json";

const STREAMABLE_HTTP_VERSIONS = SUPPORTED_PROTOCOL_VERSIONS.filter(
  (v) => v >= "2025-03-26",
);

export function buildServerCard() {
  return {
    $schema:
      "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json",
    name: MCP_SERVER_INFO.name,
    title: "Coscientist 1",
    version: MCP_SERVER_INFO.version,
    description:
      "Live Lean 4.36 RLVR telemetry, verified proofs, and feedback for Coscientist 1.",
    websiteUrl: SITE_ORIGIN,
    repository: {
      url: "https://github.com/coscientist/coscientist",
      source: "github",
      subfolder: "site",
    },
    remotes: [
      {
        type: "streamable-http",
        url: MCP_ENDPOINT_URL,
        supportedProtocolVersions: STREAMABLE_HTTP_VERSIONS,
      },
    ],
  };
}

export function buildAiCatalog() {
  return {
    specVersion: "1.0",
    entries: [
      {
        identifier: "urn:air:coscientist.app:mcp:coscientist",
        type: SERVER_CARD_MEDIA_TYPE,
        url: SERVER_CARD_URL,
      },
    ],
  };
}

export function buildApiCatalog() {
  return {
    linkset: [
      {
        anchor: MCP_ENDPOINT_URL,
        "service-desc": [
          {
            href: SERVER_CARD_URL,
            type: SERVER_CARD_MEDIA_TYPE,
          },
        ],
        "service-doc": [
          {
            href: "https://github.com/coscientist/coscientist",
            type: "text/html",
          },
        ],
      },
      {
        anchor: `${SITE_ORIGIN}/api/feedback`,
        "service-doc": [
          {
            href: "https://github.com/coscientist/coscientist/issues?q=label%3Afeedback",
            type: "text/html",
          },
        ],
      },
    ],
  };
}

const DISCOVERY_CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, If-None-Match, Accept",
  "Access-Control-Expose-Headers": "ETag",
};

function negotiateMediaType(acceptHeader: string | null, primary: string): string {
  if (!acceptHeader) return primary;
  const lower = acceptHeader.toLowerCase();
  if (lower.includes(primary) || lower.includes("*/*")) return primary;
  if (lower.includes("application/json")) return "application/json";
  return primary;
}

export function serveDiscoveryJson(
  request: Request,
  payload: unknown,
  primaryMediaType: string,
  contentLocation?: string,
): Response {
  const serialized = `${JSON.stringify(payload, null, 2)}\n`;
  const digest = createHash("sha256").update(serialized).digest("hex").slice(0, 16);
  const etag = `"${digest}"`;

  const headers: Record<string, string> = {
    ...DISCOVERY_CORS_HEADERS,
    "Cache-Control": "public, max-age=3600",
    ETag: etag,
    Vary: "Accept",
  };
  if (contentLocation) {
    headers["Content-Location"] = contentLocation;
  }

  const ifNoneMatch = request.headers.get("if-none-match");
  if (ifNoneMatch) {
    const candidates = ifNoneMatch
      .split(",")
      .map((s) => s.trim().replace(/^W\//, ""));
    if (candidates.includes("*") || candidates.includes(etag)) {
      return new Response(null, { status: 304, headers });
    }
  }

  headers["Content-Type"] = `${negotiateMediaType(
    request.headers.get("accept"),
    primaryMediaType,
  )}; charset=utf-8`;

  return new Response(serialized, { status: 200, headers });
}

export function discoveryOptionsResponse(): Response {
  return new Response(null, {
    status: 204,
    headers: DISCOVERY_CORS_HEADERS,
  });
}
