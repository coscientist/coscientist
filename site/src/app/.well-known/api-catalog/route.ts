import {
  API_CATALOG_MEDIA_TYPE,
  buildApiCatalog,
  discoveryOptionsResponse,
  serveDiscoveryJson,
} from "@/lib/mcp-discovery";

export function GET(request: Request) {
  return serveDiscoveryJson(request, buildApiCatalog(), API_CATALOG_MEDIA_TYPE);
}

export const OPTIONS = discoveryOptionsResponse;
