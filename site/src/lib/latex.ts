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

const KNOWN_OPERATORS = [
  "UniqueDiffWithinAt",
  "UniqueDiffOn",
  "ContinuousOn",
  "ContinuousAt",
  "Continuous",
  "DifferentiableWithinAt",
  "DifferentiableAt",
  "DifferentiableOn",
  "Differentiable",
  "HasDerivAt",
  "HasDerivWithinAt",
  "StrictMono",
  "StrictAnti",
  "MonotoneOn",
  "Monotone",
  "Antitone",
  "ConvexOn",
  "StrictConvexOn",
  "ConcaveOn",
  "Tendsto",
  "IsLittleO",
  "IsBigO",
  "BddAbove",
  "BddBelow",
  "IsCompact",
  "IsClosed",
  "IsOpen",
  "Injective",
  "Surjective",
  "Bijective",
  "Summable",
  "Integrable",
  "Measurable",
  "CauchySeq",
];

export function leanToLatex(statement: string): string {
  let s = statement.trim();
  if (!s) return "";

  // Clean Lean typeclass noise from extracted Mathlib terms.
  s = s.replace(/\bSet\.instMembership\.mem\s+/g, "");
  s = s.replace(/\bReal\.instLT\.lt\s+/g, "");
  s = s.replace(/\bComplex\.instNorm\.norm\s+([A-Za-z0-9_]+)/g, "\\|$1\\|");
  s = s.replace(/\bFilter\.Tendsto\b/g, "Tendsto");
  s = s.replace(/\bFilter\.atTop\b/g, "\\infty");
  s = s.replace(/\bFunction\.(Injective|Surjective|Bijective)\b/g, "$1");

  // Intervals.
  s = s.replace(/\(\s*(?:Set\.)?Icc\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "[$1, $2]");
  s = s.replace(/\(\s*(?:Set\.)?Ioo\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "($1, $2)");
  s = s.replace(/\(\s*(?:Set\.)?Ico\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "[$1, $2)");
  s = s.replace(/\(\s*(?:Set\.)?Ioc\s+([^\s()]+)\s+([^\s()]+)\s*\)/g, "($1, $2]");
  s = s.replace(/\(\s*(?:Set\.)?Ioi\s+([^\s()]+)\s*\)/g, "($1, \\infty)");
  s = s.replace(/\(\s*(?:Set\.)?Ici\s+([^\s()]+)\s*\)/g, "[$1, \\infty)");
  s = s.replace(/\(\s*(?:Set\.)?Iio\s+([^\s()]+)\s*\)/g, "(-\\infty, $1)");
  s = s.replace(/\(\s*(?:Set\.)?Iic\s+([^\s()]+)\s*\)/g, "(-\\infty, $1]");

  // Square roots and elementary real functions.
  s = replaceBalancedCall(s, "Real.sqrt", (arg) => `\\sqrt{${arg}}`);
  s = s.replace(/\bReal\.sqrt\s+([A-Za-z0-9_]+)/g, "\\sqrt{$1}");
  s = s.replace(/\bReal\.(exp|log|sin|cos|tan|sinh|cosh|tanh)\b/g, "\\$1 ");
  s = s.replace(/\bReal\.pi\b/g, "\\pi");
  s = s.replace(/\bReal\b/g, "\\mathbb{R}");
  s = s.replace(/\bComplex\b/g, "\\mathbb{C}");
  s = s.replace(/\bNat\b/g, "\\mathbb{N}");
  s = s.replace(/\bInt\b/g, "\\mathbb{Z}");
  s = s.replace(/\bRat\b/g, "\\mathbb{Q}");

  // Quantifier binders: ∀ (x y : ℝ), ... or ∀ {a b t : ℝ}, ...
  s = s.replace(
    /([∀∃])\s*[({]([A-Za-z0-9_ ]+)\s*:\s*([^)}]+)[})]\s*,/g,
    (_, q: string, vars: string, ty: string) => {
      const joined = vars.trim().split(/\s+/).join(", ");
      return `${q} ${joined} \\in ${ty.trim()},\\;`;
    },
  );
  s = s.replace(
    /([∀∃])\s*[({]([A-Za-z0-9_ ]+)\s*:\s*([^)}]+)[})]\s*\(([A-Za-z0-9_]+)\s*:\s*([^)]+)\)\s*,/g,
    (_, q: string, vars: string, ty: string, _h: string, prop: string) => {
      const joined = vars.trim().split(/\s+/).join(", ");
      return `${q} ${joined} \\in ${ty.trim()},\\; ${prop.trim()} \\to `;
    },
  );

  // Powers & exponents.
  s = s.replace(/\^\s*(\d+)/g, "^{$1}");
  s = s.replace(/⁻¹/g, "^{-1}");
  s = s.replace(/²/g, "^{2}");
  s = s.replace(/³/g, "^{3}");

  // Unicode operators & symbols.
  const replacements: [string, string][] = [
    ["∀", "\\forall "],
    ["∃", "\\exists "],
    ["ℝ", "\\mathbb{R}"],
    ["ℕ", "\\mathbb{N}"],
    ["ℤ", "\\mathbb{Z}"],
    ["ℚ", "\\mathbb{Q}"],
    ["ℂ", "\\mathbb{C}"],
    ["↔", "\\leftrightarrow "],
    ["→", "\\to "],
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
    ["...", "\\ldots"],
  ];
  for (const [from, to] of replacements) {
    s = s.split(from).join(to);
  }

  // Known Mathlib predicate/operator names rendered upright.
  for (const op of KNOWN_OPERATORS) {
    s = s.replace(new RegExp(`\\b${op}\\b`, "g"), `\\operatorname{${op}} `);
  }

  // Escape any remaining unescaped underscores inside Lean identifiers.
  s = s.replace(/([A-Za-z0-9])_([A-Za-z0-9])/g, "$1\\_$2");

  // Balance stray braces so KaTeX renders cleanly even if a long statement was truncated.
  let openBraces = 0;
  for (let i = 0; i < s.length; i++) {
    if (s[i] === "{" && s[i - 1] !== "\\") openBraces++;
    else if (s[i] === "}" && s[i - 1] !== "\\") openBraces--;
  }
  if (openBraces > 0) {
    s += "}".repeat(openBraces);
  }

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
