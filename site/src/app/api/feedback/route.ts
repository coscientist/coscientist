import { NextRequest, NextResponse } from "next/server";

const OWNER = process.env.FEEDBACK_GITHUB_OWNER ?? "coscientist";
const REPO = process.env.FEEDBACK_GITHUB_REPO ?? "coscientist";
const LABEL = "feedback";
const API_BASE = "https://api.github.com";

interface GitHubUser {
  login: string;
}

interface GitHubLabel {
  name?: string;
}

interface GitHubIssue {
  number: number;
  title: string;
  body: string | null;
  state: string;
  html_url: string;
  comments: number;
  created_at: string;
  updated_at: string;
  user: GitHubUser | null;
  labels: GitHubLabel[];
  pull_request?: unknown;
}

interface GitHubComment {
  id: number;
  body: string;
  html_url: string;
  created_at: string;
  updated_at: string;
  user: GitHubUser | null;
}

function githubHeaders(token?: string): HeadersInit {
  const headers: Record<string, string> = {
    Accept: "application/vnd.github+json",
    "User-Agent": "coscientist-feedback",
    "X-GitHub-Api-Version": "2022-11-28",
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }
  return headers;
}

function githubUrl(pathname: string, params?: Record<string, string>): string {
  const url = new URL(pathname, API_BASE);
  if (params) {
    for (const [key, value] of Object.entries(params)) {
      url.searchParams.set(key, value);
    }
  }
  return url.toString();
}

function parseIssueNumber(raw: unknown): number | null {
  if (typeof raw === "number" && Number.isInteger(raw) && raw > 0) return raw;
  if (typeof raw === "string" && /^\d+$/.test(raw)) {
    const n = Number(raw);
    return Number.isSafeInteger(n) && n > 0 ? n : null;
  }
  return null;
}

export async function GET(request: NextRequest) {
  const token = process.env.GITHUB_FEEDBACK_TOKEN;
  const headers = githubHeaders(token);
  const issueParam = request.nextUrl.searchParams.get("issue");

  if (issueParam !== null) {
    const issueNumber = parseIssueNumber(issueParam);
    if (!issueNumber) {
      return NextResponse.json({ error: "invalid issue number" }, { status: 400 });
    }

    const issueRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${issueNumber}`),
      { headers, cache: "no-store" },
    );
    if (issueRes.status === 404) {
      return NextResponse.json({ error: "feedback item not found" }, { status: 404 });
    }
    if (!issueRes.ok) {
      return NextResponse.json(
        { error: "upstream github error", status: issueRes.status },
        { status: 502 },
      );
    }

    const issue = (await issueRes.json()) as GitHubIssue;
    const hasLabel = issue.labels.some((l) => l.name === LABEL);
    if (issue.pull_request || !hasLabel) {
      return NextResponse.json({ error: "feedback item not found" }, { status: 404 });
    }

    const commentsRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${issueNumber}/comments`, {
        per_page: "100",
      }),
      { headers, cache: "no-store" },
    );
    if (!commentsRes.ok) {
      return NextResponse.json(
        { error: "upstream github error", status: commentsRes.status },
        { status: 502 },
      );
    }
    const comments = (await commentsRes.json()) as GitHubComment[];

    return NextResponse.json(
      {
        issue: {
          number: issue.number,
          title: issue.title,
          body: issue.body ?? "",
          state: issue.state,
          url: issue.html_url,
          created_at: issue.created_at,
          updated_at: issue.updated_at,
        },
        comments: comments.map((c) => ({
          id: c.id,
          author: c.user?.login ?? "unknown",
          body: c.body,
          url: c.html_url,
          created_at: c.created_at,
        })),
      },
      { headers: { "Cache-Control": "no-store" } },
    );
  }

  const stateParam = request.nextUrl.searchParams.get("state");
  const state =
    stateParam === "closed" || stateParam === "all" ? stateParam : "open";

  const listRes = await fetch(
    githubUrl(`/repos/${OWNER}/${REPO}/issues`, {
      labels: LABEL,
      state,
      per_page: "50",
    }),
    { headers, cache: "no-store" },
  );
  if (!listRes.ok) {
    return NextResponse.json(
      { error: "upstream github error", status: listRes.status },
      { status: 502 },
    );
  }

  const rawIssues = (await listRes.json()) as GitHubIssue[];
  const items = rawIssues
    .filter((i) => !i.pull_request)
    .map((i) => ({
      number: i.number,
      title: i.title,
      body: i.body ?? "",
      state: i.state,
      comments: i.comments,
      url: i.html_url,
      created_at: i.created_at,
      updated_at: i.updated_at,
    }));

  return NextResponse.json(
    { items },
    { headers: { "Cache-Control": "no-store" } },
  );
}

export async function POST(request: NextRequest) {
  const token = process.env.GITHUB_FEEDBACK_TOKEN;
  if (!token) {
    return NextResponse.json(
      {
        error: "feedback writes require GITHUB_FEEDBACK_TOKEN",
        fallback_url: `https://github.com/${OWNER}/${REPO}/issues/new?labels=${LABEL}`,
      },
      { status: 503 },
    );
  }

  let payload: unknown;
  try {
    payload = await request.json();
  } catch {
    return NextResponse.json({ error: "invalid json body" }, { status: 400 });
  }

  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    return NextResponse.json({ error: "json object required" }, { status: 400 });
  }

  const record = payload as Record<string, unknown>;
  const rawBody = typeof record.body === "string" ? record.body.trim() : "";
  if (!rawBody || rawBody.length > 4000) {
    return NextResponse.json(
      { error: "body must be 1 to 4000 characters" },
      { status: 400 },
    );
  }

  const rawAuthor =
    typeof record.author === "string" ? record.author.trim().slice(0, 80) : "";
  const formattedBody = rawAuthor
    ? `From: ${rawAuthor}\n\n${rawBody}`
    : rawBody;
  const headers = {
    ...githubHeaders(token),
    "Content-Type": "application/json",
  };

  if (record.issue !== undefined) {
    const issueNumber = parseIssueNumber(record.issue);
    if (!issueNumber) {
      return NextResponse.json({ error: "invalid issue number" }, { status: 400 });
    }

    const checkRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${issueNumber}`),
      { headers: githubHeaders(token), cache: "no-store" },
    );
    if (checkRes.status === 404) {
      return NextResponse.json({ error: "feedback item not found" }, { status: 404 });
    }
    if (!checkRes.ok) {
      return NextResponse.json(
        { error: "upstream github error", status: checkRes.status },
        { status: 502 },
      );
    }
    const existing = (await checkRes.json()) as GitHubIssue;
    if (existing.pull_request || !existing.labels.some((l) => l.name === LABEL)) {
      return NextResponse.json({ error: "feedback item not found" }, { status: 404 });
    }

    const commentRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${issueNumber}/comments`),
      {
        method: "POST",
        headers,
        body: JSON.stringify({ body: formattedBody }),
      },
    );
    if (!commentRes.ok) {
      return NextResponse.json(
        { error: "upstream github error", status: commentRes.status },
        { status: 502 },
      );
    }
    const created = (await commentRes.json()) as GitHubComment;
    return NextResponse.json(
      {
        issue: issueNumber,
        comment_id: created.id,
        url: created.html_url,
        created_at: created.created_at,
      },
      { status: 201 },
    );
  }

  const firstLine = rawBody.split(/\r?\n/, 1)[0] ?? "Feedback";
  const rawTitle =
    typeof record.title === "string" && record.title.trim()
      ? record.title.trim()
      : firstLine;
  const title = rawTitle.slice(0, 120);

  const createRes = await fetch(githubUrl(`/repos/${OWNER}/${REPO}/issues`), {
    method: "POST",
    headers,
    body: JSON.stringify({
      title,
      body: formattedBody,
      labels: [LABEL],
    }),
  });
  if (!createRes.ok) {
    return NextResponse.json(
      { error: "upstream github error", status: createRes.status },
      { status: 502 },
    );
  }

  const created = (await createRes.json()) as GitHubIssue;
  return NextResponse.json(
    {
      number: created.number,
      title: created.title,
      state: created.state,
      url: created.html_url,
      created_at: created.created_at,
    },
    { status: 201 },
  );
}
