import { createMcpHandler } from "mcp-handler";
import { z } from "zod";
import {
  listFeedback,
  listFeedbackInputSchema,
  submitFeedback,
  submitFeedbackInputSchema,
} from "@/lib/feedback";
import { MCP_SERVER_INFO } from "@/lib/mcp-discovery";
import { loadStatusPayload } from "@/lib/telemetry";

const MCP_CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
  "Access-Control-Allow-Headers":
    "Content-Type, Accept, MCP-Protocol-Version, Mcp-Session-Id, Last-Event-ID",
  "Access-Control-Expose-Headers": "MCP-Protocol-Version, Mcp-Session-Id",
};

const mcpHandler = createMcpHandler(
  (server) => {
    server.registerTool(
      "get_status",
      {
        title: "Get Coscientist 1 Status",
        description:
          "Return live RLVR training telemetry and frozen benchmark scores across Coscientist 1 versions.",
        inputSchema: z.object({
          version: z
            .string()
            .trim()
            .min(1)
            .max(64)
            .optional()
            .describe("Optional version id such as v4, base-clean, v2, v1, base-v0."),
        }),
        annotations: {
          readOnlyHint: true,
          destructiveHint: false,
          idempotentHint: true,
          openWorldHint: false,
        },
      },
      async ({ version }) => {
        const payload = loadStatusPayload();
        const selected = version
          ? payload.versions.filter((v) => v.id === version || v.label === version)
          : payload.versions;

        if (version && selected.length === 0) {
          return {
            isError: true,
            content: [
              {
                type: "text",
                text: `Unknown version "${version}". Available: ${payload.versions
                  .map((v) => v.id)
                  .join(", ")}`,
              },
            ],
          };
        }

        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(
                { updated_at: payload.updated_at, versions: selected },
                null,
                2,
              ),
            },
          ],
        };
      },
    );

    server.registerTool(
      "list_verified_wins",
      {
        title: "List Verified Lean 4 Proofs and Counterexamples",
        description:
          "Return recent kernel-verified Lean 4.36 proofs and disproofs harvested by Coscientist 1 RLVR.",
        inputSchema: z.object({
          outcome: z.enum(["PROVED", "DISPROVED"]).optional(),
          domain: z.string().trim().min(1).max(64).optional(),
          limit: z.number().int().min(1).max(50).optional(),
        }),
        annotations: {
          readOnlyHint: true,
          destructiveHint: false,
          idempotentHint: true,
          openWorldHint: false,
        },
      },
      async ({ outcome, domain, limit }) => {
        const payload = loadStatusPayload();
        const active =
          payload.versions.find((v) => v.running && v.recent_wins) ??
          payload.versions.find((v) => v.recent_wins);

        const wins = (active?.recent_wins ?? [])
          .filter((w) => !outcome || w.outcome === outcome)
          .filter(
            (w) =>
              !domain ||
              w.domain.toLowerCase().includes(domain.toLowerCase()),
          )
          .slice(0, limit ?? 12);

        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(
                {
                  version: active?.id ?? null,
                  total_verified_wins: active?.totals.verified_wins ?? 0,
                  proved_wins: active?.totals.proved_wins ?? 0,
                  disproved_wins: active?.totals.disproved_wins ?? 0,
                  domain_share: active?.domain_share ?? [],
                  recent_wins: wins,
                },
                null,
                2,
              ),
            },
          ],
        };
      },
    );

    server.registerTool(
      "list_feedback",
      {
        title: "List Feedback Threads",
        description:
          "List Coscientist feedback issues or read one issue thread with replies from coscientist/coscientist.",
        inputSchema: listFeedbackInputSchema,
        annotations: {
          readOnlyHint: true,
          destructiveHint: false,
          idempotentHint: true,
          openWorldHint: true,
        },
      },
      async (input) => {
        const result = await listFeedback(input);
        if (!result.ok) {
          return {
            isError: true,
            content: [{ type: "text", text: result.error }],
          };
        }
        return {
          content: [{ type: "text", text: JSON.stringify(result.data, null, 2) }],
        };
      },
    );

    server.registerTool(
      "submit_feedback",
      {
        title: "Submit Feedback or Reply",
        description:
          "Open a new feedback issue on coscientist/coscientist or add a comment to an existing feedback thread.",
        inputSchema: submitFeedbackInputSchema,
        annotations: {
          readOnlyHint: false,
          destructiveHint: false,
          idempotentHint: false,
          openWorldHint: true,
        },
      },
      async (input) => {
        const result = await submitFeedback(input);
        if (!result.ok) {
          return {
            isError: true,
            content: [
              {
                type: "text",
                text: JSON.stringify({
                  error: result.error,
                  fallback_url: result.fallback_url,
                }),
              },
            ],
          };
        }
        return {
          content: [{ type: "text", text: JSON.stringify(result.data, null, 2) }],
        };
      },
    );

    server.registerResource(
      "status",
      "coscientist://status",
      {
        title: "Coscientist 1 Live Status",
        description: "Sanitized JSON telemetry across all Coscientist 1 versions.",
        mimeType: "application/json",
      },
      async (uri) => ({
        contents: [
          {
            uri: uri.href,
            mimeType: "application/json",
            text: JSON.stringify(loadStatusPayload(), null, 2),
          },
        ],
      }),
    );
  },
  {
    serverInfo: MCP_SERVER_INFO,
    instructions:
      "Inspect live Coscientist 1 Lean 4.36 RLVR telemetry, verified proofs, and GitHub-backed feedback.",
    experimental_webMcp: {
      tools: ["get_status", "list_verified_wins", "list_feedback"],
    },
  },
);

async function withCors(request: Request): Promise<Response> {
  const response = await mcpHandler(request);
  const headers = new Headers(response.headers);
  for (const [key, value] of Object.entries(MCP_CORS_HEADERS)) {
    if (!headers.has(key)) {
      headers.set(key, value);
    }
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

export const GET = withCors;
export const POST = withCors;
export const DELETE = withCors;

export function OPTIONS() {
  return new Response(null, { status: 204, headers: MCP_CORS_HEADERS });
}
