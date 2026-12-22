import { NextRequest, NextResponse } from "next/server";
import {
  listFeedback,
  listFeedbackInputSchema,
  submitFeedback,
  submitFeedbackInputSchema,
} from "@/lib/feedback";

export async function GET(request: NextRequest) {
  const issueParam = request.nextUrl.searchParams.get("issue");
  const stateParam = request.nextUrl.searchParams.get("state");

  const parsed = listFeedbackInputSchema.safeParse({
    issue: issueParam !== null ? Number(issueParam) : undefined,
    state: stateParam ?? undefined,
  });
  if (!parsed.success) {
    return NextResponse.json(
      { error: "invalid query parameters" },
      { status: 400 },
    );
  }

  const result = await listFeedback(parsed.data);
  if (!result.ok) {
    return NextResponse.json(
      { error: result.error, fallback_url: result.fallback_url },
      { status: result.status },
    );
  }

  return NextResponse.json(result.data, {
    status: result.status,
    headers: { "Cache-Control": "no-store" },
  });
}

export async function POST(request: NextRequest) {
  let payload: unknown;
  try {
    payload = await request.json();
  } catch {
    return NextResponse.json({ error: "invalid json body" }, { status: 400 });
  }

  const parsed = submitFeedbackInputSchema.safeParse(payload);
  if (!parsed.success) {
    return NextResponse.json(
      { error: parsed.error.issues[0]?.message ?? "invalid request body" },
      { status: 400 },
    );
  }

  const result = await submitFeedback(parsed.data);
  if (!result.ok) {
    return NextResponse.json(
      { error: result.error, fallback_url: result.fallback_url },
      { status: result.status },
    );
  }

  return NextResponse.json(result.data, { status: result.status });
}
