import {
  AI_CATALOG_MEDIA_TYPE,
  buildAiCatalog,
  discoveryOptionsResponse,
  serveDiscoveryJson,
} from "@/lib/mcp-discovery";

export function GET(request: Request) {
  return serveDiscoveryJson(request, buildAiCatalog(), AI_CATALOG_MEDIA_TYPE);
}

export const OPTIONS = discoveryOptionsResponse;
