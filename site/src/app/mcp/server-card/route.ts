import {
  buildServerCard,
  discoveryOptionsResponse,
  SERVER_CARD_MEDIA_TYPE,
  serveDiscoveryJson,
} from "@/lib/mcp-discovery";

export function GET(request: Request) {
  return serveDiscoveryJson(request, buildServerCard(), SERVER_CARD_MEDIA_TYPE);
}

export const OPTIONS = discoveryOptionsResponse;
