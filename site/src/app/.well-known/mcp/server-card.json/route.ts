import {
  buildServerCard,
  discoveryOptionsResponse,
  SERVER_CARD_MEDIA_TYPE,
  SERVER_CARD_URL,
  serveDiscoveryJson,
} from "@/lib/mcp-discovery";

export function GET(request: Request) {
  return serveDiscoveryJson(
    request,
    buildServerCard(),
    SERVER_CARD_MEDIA_TYPE,
    SERVER_CARD_URL,
  );
}

export const OPTIONS = discoveryOptionsResponse;
