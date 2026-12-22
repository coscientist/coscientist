import katex from "katex";

export interface MathSegment {
  type: "text" | "inline" | "display";
  value: string;
}

const MATH_DELIMITER_RE =
  /(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$)/g;

export function parseMathSegments(text: string): MathSegment[] {
  const segments: MathSegment[] = [];
  let lastIndex = 0;

  for (const match of text.matchAll(MATH_DELIMITER_RE)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      segments.push({ type: "text", value: text.slice(lastIndex, idx) });
    }
    const token = match[0];
    if (token.startsWith("$$") && token.endsWith("$$")) {
      segments.push({ type: "display", value: token.slice(2, -2).trim() });
    } else if (token.startsWith("\\[") && token.endsWith("\\]")) {
      segments.push({ type: "display", value: token.slice(2, -2).trim() });
    } else if (token.startsWith("\\(") && token.endsWith("\\)")) {
      segments.push({ type: "inline", value: token.slice(2, -2).trim() });
    } else if (token.startsWith("$") && token.endsWith("$")) {
      segments.push({ type: "inline", value: token.slice(1, -1).trim() });
    }
    lastIndex = idx + token.length;
  }

  if (lastIndex < text.length) {
    segments.push({ type: "text", value: text.slice(lastIndex) });
  }
  return segments;
}

function replaceBalancedCall(
  input: string,
  fnName: string,
  formatter: (arg: string) => string,
): string {
  const prefix = `${fnName} (`;
  let out = input;
  let searchFrom = 0;

  while (true) {
    const start = out.indexOf(prefix, searchFrom);
    if (start === -1) break;
    let depth = 0;
    let end = -1;
    for (let i = start + fnName.length + 1; i < out.length; i++) {
      const ch = out[i];
      if (ch === "(") depth++;
      else if (ch === ")") {
        depth--;
        if (depth === 0) {
          end = i;
          break;
        }
      }
    }
    if (end === -1) break;
    const inner = out.slice(start + prefix.length, end);
    const replacement = formatter(inner);
    out = out.slice(0, start) + replacement + out.slice(end + 1);
    searchFrom = start + replacement.length;
  }
  return out;
}

function formatBinder(varsRaw: string, tyRaw: string): string {
  const vars = varsRaw.trim().split(/\s+/).join(", ");
  const ty = tyRaw.trim();
  // A set of reals is a subset of ℝ, not an element of "Set ℝ".
  const subset = ty.match(/^Set\s+(\S+)$/);
  if (subset) return `${vars} \\subseteq ${subset[1]}`;
  if (ty.includes("→") || ty.includes("\\to")) {
    const fnTy = ty.replace(/→/g, "\\to ");
    return `${vars} : ${fnTy}`;
  }
  return `${vars} \\in ${ty}`;
}

const SUBSCRIPT_MAP: Record<string, string> = {
  "₀": "_0",
  "₁": "_1",
  "₂": "_2",
  "₃": "_3",
  "₄": "_4",
  "₅": "_5",
  "₆": "_6",
  "₇": "_7",
  "₈": "_8",
  "₉": "_9",
};

const KNOWN_OPERATORS = [
  "ContinuousOn",
  "ContinuousAt",
  "Continuous",
  "DifferentiableAt",
  "DifferentiableOn",
  "Differentiable",
  "StrictMono",
  "StrictAnti",
  "MonotoneOn",
  "Monotone",
  "ConvexOn",
  "StrictConvexOn",
  "ConcaveOn",
  "IsCompact",
  "IsClosed",
  "IsOpen",
  "Injective",
  "Surjective",
  "Bijective",
];

export function leanToLatex(statement: string): string {
  let s = statement.trim();
  if (!s) return "";

  // Unicode subscripts first so variables become L_1, x_0, etc.
  for (const [sub, repl] of Object.entries(SUBSCRIPT_MAP)) {
    s = s.split(sub).join(repl);
  }

  s = s.replace(/\bFunction\.(Injective|Surjective|Bijective)\b/g, "$1");
  s = s.replace(/\bComplex\.re\b/g, "\\operatorname{Re}");
  s = s.replace(/\(\s*(\d+)\s*:\s*[ℝℕℤℚℂ]\s*\)/g, "$1");
  s = s.replace(/\bx0\b/g, "x_0");
  s = s.replace(/\bReal\b(?!\.)/g, "ℝ");
  s = s.replace(/\bfun\s+([A-Za-z0-9_ ]+?)\s*(?:=>|↦)\s*/g, "$1 ↦ ");
  // Prefix Iff (A) (B) reads as A ↔ B; keep the parentheses only around compound sides.
  s = s.replace(/\bIff\s+\(([^()]*)\)\s+\(([^()]*)\)/g, (_, a: string, b: string) => {
    const side = (x: string) => (/[→↔∧∨∀∃]/.test(x) ? `(${x})` : x);
    return `${side(a)} ↔ ${side(b)}`;
  });

  // Intervals (parenthesized or bare).
  s = s.replace(/\(\s*(?:Set\.)?Icc\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "[$1, $2]");
  s = s.replace(/\(\s*(?:Set\.)?Ioo\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "($1, $2)");
  s = s.replace(/\(\s*(?:Set\.)?Ico\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "[$1, $2)");
  s = s.replace(/\(\s*(?:Set\.)?Ioc\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "($1, $2]");
  s = s.replace(/\(\s*(?:Set\.)?Ioi\s+([^\s()]+)\s*\)/g, "($1, \\infty)");
  s = s.replace(/\(\s*(?:Set\.)?Ici\s+([^\s()]+)\s*\)/g, "[$1, \\infty)");
  s = s.replace(/\(\s*(?:Set\.)?Iio\s+([^\s()]+)\s*\)/g, "(-\\infty, $1)");
  s = s.replace(/\(\s*(?:Set\.)?Iic\s+([^\s()]+)\s*\)/g, "(-\\infty, $1]");
  s = s.replace(/\bSet\.Icc\s+([^\s(),]+)\s+([^\s(),]+)/g, "[$1, $2]");
  s = s.replace(/\bSet\.Ioo\s+([^\s(),]+)\s+([^\s(),]+)/g, "($1, $2)");
  s = s.replace(/\bSet\.Ico\s+([^\s(),]+)\s+([^\s(),]+)/g, "[$1, $2)");
  s = s.replace(/\bSet\.Ioc\s+([^\s(),]+)\s+([^\s(),]+)/g, "($1, $2]");
  s = s.replace(/\bSet\.Ioi\s+([^\s(),]+)/g, "($1, \\infty)");
  s = s.replace(/\bSet\.Ici\s+([^\s(),]+)/g, "[$1, \\infty)");
  s = s.replace(/\bSet\.Iio\s+([^\s(),]+)/g, "(-\\infty, $1)");
  s = s.replace(/\bSet\.Iic\s+([^\s(),]+)/g, "(-\\infty, $1]");

  // Human-readable analysis predicates instead of raw Lean identifiers.
  s = s.replace(/\bStrictConvexOn\s+ℝ\s+Set\.univ\s+([a-zA-Z])\b/g, "$1 \\text{ strictly convex on } \\mathbb{R}");
  s = s.replace(/\bConvexOn\s+ℝ\s+Set\.univ\s+([a-zA-Z])\b/g, "$1 \\text{ convex on } \\mathbb{R}");
  s = s.replace(/\bContinuousOn\s+([a-zA-Z])\s+(\([^)]+\)|\[[^\]]+\])/g, "$1 \\text{ continuous on } $2");
  s = s.replace(/\bContinuous\s+([a-zA-Z])\b/g, "$1 \\text{ continuous}");
  s = s.replace(/\bDifferentiable\s+ℝ\s+(\\operatorname\{\w+\}|[^\s,→]+\b)/g, "$1 \\text{ differentiable}");
  s = s.replace(/\bMonotone\s+([a-zA-Z])\b/g, "$1 \\text{ monotone}");
  s = s.replace(/\bConvex\s+ℝ\s+([a-zA-Z])\b/g, "$1 \\text{ convex}");
  s = s.replace(/\bIsPreconnected\s+([a-zA-Z])\b/g, "$1 \\text{ preconnected}");
  s = s.replace(/\bStrictMono\s+([a-zA-Z])\b/g, "$1 \\text{ strictly increasing}");
  s = s.replace(/\bInjective\s+([a-zA-Z])\b/g, "$1 \\text{ injective}");
  s = s.replace(/\bSet\.univ\b/g, "\\mathbb{R}");

  // Parenthesized quantifier chains: ∀ (f : ℝ → ℝ) (a : ℝ), ...
  s = s.replace(
    /([∀∃])\s*((?:[({][^(){}]+:[^{}()]+[})]\s*)+),/g,
    (_, q: string, groups: string) => {
      const parts: string[] = [];
      for (const m of groups.matchAll(/[({]\s*([^:(){}]+?)\s*:\s*([^(){}]+?)\s*[})]/g)) {
        parts.push(formatBinder(m[1], m[2]));
      }
      return `${q} ${parts.join(",\\; ")},\\;`;
    },
  );

  // Unparenthesized quantifiers: ∀ x y : ℝ, or ∃ δ : ℝ,
  s = s.replace(
    /([∀∃])\s+([A-Za-z0-9_α-ωΑ-Ω ]+?)\s*:\s*(ℝ|ℕ|ℤ|ℚ|ℂ)\s*,/g,
    (_, q: string, vars: string, ty: string) => `${q} ${formatBinder(vars, ty)},\\;`,
  );

  // Derivatives: deriv f 0 -> f'(0), deriv f x -> f'(x)
  s = s.replace(/\bderiv\s+([a-zA-Z])\s+([a-zA-Z0-9_]+)\b/g, "$1'($2)");

  // Elementary real functions.
  s = replaceBalancedCall(s, "Real.sqrt", (arg) => `\\sqrt{${arg}}`);
  s = s.replace(/\bReal\.sqrt\s+([A-Za-z0-9_]+)/g, "\\sqrt{$1}");
  s = replaceBalancedCall(s, "Real.exp", (arg) => `e^{${arg}}`);
  s = s.replace(/\bReal\.exp\s+([A-Za-z0-9_]+)/g, "e^{$1}");
  s = replaceBalancedCall(s, "Real.log", (arg) => `\\ln(${arg})`);
  s = s.replace(/\bReal\.log\s+([A-Za-z0-9_]+)/g, "\\ln $1");
  s = replaceBalancedCall(s, "Real.sin", (arg) => `\\sin(${arg})`);
  s = s.replace(/\bReal\.sin\s+([A-Za-z0-9_]+)/g, "\\sin $1");
  s = replaceBalancedCall(s, "Real.cos", (arg) => `\\cos(${arg})`);
  s = s.replace(/\bReal\.cos\s+([A-Za-z0-9_]+)/g, "\\cos $1");
  s = s.replace(/\bReal\.pi\b/g, "\\pi");

  // Clean Lean function applications: f x -> f(x), f 0 -> f(0), g y -> g(y), u n -> u_n
  s = s.replace(/\b([fg])\s+([xyzab0])\b/g, "$1($2)");
  s = s.replace(/\b([uv])\s+([nk])\b/g, "$1_$2");

  // Powers before fractions.
  s = s.replace(/\s*\^\s*(\d+)/g, "^{$1}");
  s = s.replace(/⁻¹/g, "^{-1}");
  s = s.replace(/²/g, "^{2}");
  s = s.replace(/³/g, "^{3}");

  // Clean simple fractions: (x + y) / 2 -> \frac{x + y}{2}, 4 / (a + b) -> \frac{4}{a + b}, x / y -> \frac{x}{y}
  s = s.replace(/\(([^()]+)\)\s*\/\s*\(([^()]+)\)/g, "\\frac{$1}{$2}");
  s = s.replace(/\(([^()]+)\)\s*\/\s*([A-Za-z0-9_]+)/g, "\\frac{$1}{$2}");
  s = s.replace(/([A-Za-z0-9_]+)\s*\/\s*\(([^()]+)\)/g, "\\frac{$1}{$2}");
  s = s.replace(/\b([A-Za-z0-9_]+)\s*\/\s*([A-Za-z0-9_]+)\b/g, "\\frac{$1}{$2}");
  s = s.replace(/\(\\frac\{([^{}]+)\}\{([^{}]+)\}\)/g, "\\left(\\frac{$1}{$2}\\right)");

  // Multiplication cleanup: 2 * x * y -> 2xy, (a) * (b) -> (a)(b)
  s = s.replace(/\s*\*\s*/g, " ");

  // Unicode math operators.
  const replacements: [string, string][] = [
    ["∀", "\\forall "],
    ["∃", "\\exists "],
    ["ℝ", "\\mathbb{R}"],
    ["ℕ", "\\mathbb{N}"],
    ["ℤ", "\\mathbb{Z}"],
    ["ℚ", "\\mathbb{Q}"],
    ["ℂ", "\\mathbb{C}"],
    ["↔", "\\iff "],
    ["→", "\\implies "],
    ["↦", "\\mapsto "],
    ["≤", "\\le "],
    ["≥", "\\ge "],
    ["≠", "\\neq "],
    ["∉", "\\notin "],
    ["∈", "\\in "],
    ["⊆", "\\subseteq "],
    ["∪", "\\cup "],
    ["∩", "\\cap "],
    ["∧", "\\land "],
    ["∨", "\\lor "],
    ["¬", "\\neg "],
    ["∞", "\\infty"],
    ["∑", "\\sum "],
    ["∏", "\\prod "],
    ["∫", "\\int "],
    ["×", "\\times "],
    ["‖", "\\|"],
    ["ε", "\\varepsilon"],
    ["δ", "\\delta"],
    ["α", "\\alpha"],
    ["β", "\\beta"],
    ["γ", "\\gamma"],
    ["λ", "\\lambda"],
    ["μ", "\\mu"],
    ["π", "\\pi"],
    ["σ", "\\sigma"],
    ["φ", "\\varphi"],
    ["ω", "\\omega"],
  ];
  for (const [from, to] of replacements) {
    s = s.split(from).join(to);
  }

  for (const op of KNOWN_OPERATORS) {
    s = s.replace(new RegExp(`\\b${op}\\b`, "g"), `\\operatorname{${op}} `);
  }

  // Any Lean name still left is set upright; in math italics "Isometry" would read as a product of letters.
  s = s.replace(
    /\\(?:text|operatorname|mathbb)\{[^{}]*\}|\\[A-Za-z]+|\b[A-Za-z]{2,}[A-Za-z0-9]*(?:\.[A-Za-z0-9]+)*\b/g,
    (token) => (token.startsWith("\\") ? token : `\\operatorname{${token}}\\;`),
  );

  return s.replace(/\s+/g, " ").trim();
}

export function renderLatexToHtml(tex: string, displayMode = false): string {
  return katex.renderToString(tex, {
    displayMode,
    throwOnError: false,
    strict: false,
    output: "htmlAndMathml",
  });
}
