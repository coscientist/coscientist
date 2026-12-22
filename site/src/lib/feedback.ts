import { z } from "zod";

const OWNER = process.env.FEEDBACK_GITHUB_OWNER ?? "coscientist";
const REPO = process.env.FEEDBACK_GITHUB_REPO ?? "coscientist";
const LABEL = "feedback";
const API_BASE = "https://api.github.com";

export const FEEDBACK_FALLBACK_URL = `https://github.com/${OWNER}/${REPO}/issues/new?labels=${LABEL}`;

export const listFeedbackInputSchema = z.object({
  issue: z.number().int().positive().optional(),
  state: z.enum(["open", "closed", "all"]).optional(),
});

export const submitFeedbackInputSchema = z.object({
  body: z.string().trim().min(1).max(4000),
  title: z.string().trim().max(120).optional(),
  author: z.string().trim().max(80).optional(),
  issue: z.number().int().positive().optional(),
});

export type ListFeedbackInput = z.infer<typeof listFeedbackInputSchema>;
export type SubmitFeedbackInput = z.infer<typeof submitFeedbackInputSchema>;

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

export type FeedbackResult<T> =
  | { ok: true; status: number; data: T }
  | { ok: false; status: number; error: string; fallback_url?: string };

function githubHeaders(token?: string): Record<string, string> {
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

export async function listFeedback(
  input: ListFeedbackInput = {},
): Promise<FeedbackResult<unknown>> {
  const token = process.env.GITHUB_FEEDBACK_TOKEN;
  const headers = githubHeaders(token);

  if (input.issue !== undefined) {
    const issueRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${input.issue}`),
      { headers, cache: "no-store" },
    );
    if (issueRes.status === 404) {
      return { ok: false, status: 404, error: "feedback item not found" };
    }
    if (!issueRes.ok) {
      return {
        ok: false,
        status: 502,
        error: `upstream github error (${issueRes.status})`,
      };
    }

    const issue = (await issueRes.json()) as GitHubIssue;
    if (issue.pull_request || !issue.labels.some((l) => l.name === LABEL)) {
      return { ok: false, status: 404, error: "feedback item not found" };
    }

    const commentsRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${input.issue}/comments`, {
        per_page: "100",
      }),
      { headers, cache: "no-store" },
    );
    if (!commentsRes.ok) {
      return {
        ok: false,
        status: 502,
        error: `upstream github error (${commentsRes.status})`,
      };
    }

    const comments = (await commentsRes.json()) as GitHubComment[];
    return {
      ok: true,
      status: 200,
      data: {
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
    };
  }

  const state = input.state ?? "open";
  const listRes = await fetch(
    githubUrl(`/repos/${OWNER}/${REPO}/issues`, {
      labels: LABEL,
      state,
      per_page: "50",
    }),
    { headers, cache: "no-store" },
  );
  if (!listRes.ok) {
    return {
      ok: false,
      status: 502,
      error: `upstream github error (${listRes.status})`,
    };
  }

  const rawIssues = (await listRes.json()) as GitHubIssue[];
  return {
    ok: true,
    status: 200,
    data: {
      items: rawIssues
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
        })),
    },
  };
}

export async function submitFeedback(
  input: SubmitFeedbackInput,
): Promise<FeedbackResult<unknown>> {
  const token = process.env.GITHUB_FEEDBACK_TOKEN;
  if (!token) {
    return {
      ok: false,
      status: 503,
      error: "feedback writes require GITHUB_FEEDBACK_TOKEN",
      fallback_url: FEEDBACK_FALLBACK_URL,
    };
  }

  const formattedBody = input.author
    ? `From: ${input.author}\n\n${input.body}`
    : input.body;
  const headers = {
    ...githubHeaders(token),
    "Content-Type": "application/json",
  };

  if (input.issue !== undefined) {
    const checkRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${input.issue}`),
      { headers: githubHeaders(token), cache: "no-store" },
    );
    if (checkRes.status === 404) {
      return { ok: false, status: 404, error: "feedback item not found" };
    }
    if (!checkRes.ok) {
      return {
        ok: false,
        status: 502,
        error: `upstream github error (${checkRes.status})`,
      };
    }
    const existing = (await checkRes.json()) as GitHubIssue;
    if (existing.pull_request || !existing.labels.some((l) => l.name === LABEL)) {
      return { ok: false, status: 404, error: "feedback item not found" };
    }

    const commentRes = await fetch(
      githubUrl(`/repos/${OWNER}/${REPO}/issues/${input.issue}/comments`),
      {
        method: "POST",
        headers,
        body: JSON.stringify({ body: formattedBody }),
      },
    );
    if (!commentRes.ok) {
      return {
        ok: false,
        status: 502,
        error: `upstream github error (${commentRes.status})`,
      };
    }

    const created = (await commentRes.json()) as GitHubComment;
    return {
      ok: true,
      status: 201,
      data: {
        issue: input.issue,
        comment_id: created.id,
        url: created.html_url,
        created_at: created.created_at,
      },
    };
  }

  const firstLine = input.body.split(/\r?\n/, 1)[0] ?? "Feedback";
  const title = (input.title || firstLine).slice(0, 120);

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
    return {
      ok: false,
      status: 502,
      error: `upstream github error (${createRes.status})`,
    };
  }

  const created = (await createRes.json()) as GitHubIssue;
  return {
    ok: true,
    status: 201,
    data: {
      number: created.number,
      title: created.title,
      state: created.state,
      url: created.html_url,
      created_at: created.created_at,
    },
  };
}
