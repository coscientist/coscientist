"use client";

import * as React from "react";
import { parseMathSegments, renderLatexToHtml } from "@/lib/latex";

export function Latex({
  tex,
  displayMode = false,
  title,
  className,
}: {
  tex: string;
  displayMode?: boolean;
  title?: string;
  className?: string;
}) {
  const html = React.useMemo(
    () => renderLatexToHtml(tex, displayMode),
    [tex, displayMode],
  );

  if (displayMode) {
    return (
      <div
        title={title}
        className={className}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }

  return (
    <span
      title={title}
      className={className}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}

export function MathText({
  text,
  className,
}: {
  text: string;
  className?: string;
}) {
  const segments = React.useMemo(() => parseMathSegments(text), [text]);

  return (
    <span className={className}>
      {segments.map((seg, idx) =>
        seg.type === "text" ? (
          <React.Fragment key={idx}>{seg.value}</React.Fragment>
        ) : (
          <Latex
            key={idx}
            tex={seg.value}
            displayMode={seg.type === "display"}
          />
        ),
      )}
    </span>
  );
}
