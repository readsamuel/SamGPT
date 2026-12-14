"use client";

import { Layers, Loader2 } from "lucide-react";
import type { ContextInfo } from "@/lib/api";
import { cn, fmtNum } from "@/lib/utils";
import { Tooltip } from "../ui";

export interface MeterState extends ContextInfo {
  live: number;          // reply tokens streamed so far in the current reply (estimated: after a summary,
}                        // the numbers are the server's estimate rather than a real count)

/** How full the model's context is: what the next message would carry, against what fits. */
export function ContextMeter({ ctx }: { ctx: MeterState }) {
  const used = ctx.prompt_tokens + (ctx.live || ctx.completion_tokens || 0);
  const pct = Math.min(100, Math.round((used / ctx.budget) * 100));
  const tone = ctx.dropped > 0 || pct >= 90 ? "red" : pct >= 70 ? "amber" : "ok";
  const bar = { red: "bg-danger", amber: "bg-warning", ok: "bg-accent" }[tone];

  const details = (
    <div className="w-64 space-y-1.5 py-0.5 text-xs">
      <div className="font-medium text-foreground">Context</div>
      <div className="text-muted">
        {ctx.estimated ? "About " : ""}{fmtNum(used)} of {fmtNum(ctx.budget)} tokens. Another {fmtNum(ctx.max_tokens)} are
        kept free for the reply ({fmtNum(ctx.window)} in total).
      </div>
      {ctx.summarized > 0 && (
        <div className="text-[#b9a3ff]">The first {ctx.summarized} messages are summarised: the model sees a summary of them, not the full text.</div>
      )}
      {ctx.summarizing && <div className="text-[#b9a3ff]">Summarising older messages…</div>}
      {ctx.dropped > 0 && (
        <div className="text-[#ff8a8e]">
          {ctx.dropped} older {ctx.dropped === 1 ? "message" : "messages"} didn&apos;t fit and {ctx.dropped === 1 ? "was" : "were"} left
          out of the last reply.
        </div>
      )}
      {pct >= 70 && !ctx.summarizing && ctx.dropped === 0 && (
        <div className="text-subtle">When it gets full, the helper summarises the oldest messages so nothing is simply cut off.</div>
      )}
    </div>
  );

  return (
    <Tooltip label={details} side="bottom">
      <div className="hidden cursor-default items-center gap-2 rounded-full border border-border bg-surface px-3 py-1 text-xs text-muted md:inline-flex">
        {ctx.summarizing ? <Loader2 className="h-3.5 w-3.5 animate-spin text-[#b9a3ff]" /> : <Layers className="h-3.5 w-3.5" />}
        <span className="h-1 w-12 overflow-hidden rounded-full bg-surface-3">
          <span className={cn("block h-full rounded-full transition-all duration-500", bar)} style={{ width: `${Math.max(2, pct)}%` }} />
        </span>
        <span className={cn("font-mono text-[11px]", tone === "red" && "text-[#ff8a8e]", tone === "amber" && "text-[#ffc961]")}>
          {ctx.estimated ? "~" : ""}{pct}%
        </span>
        {ctx.summarized > 0 && <span className="text-[11px] text-[#b9a3ff]">summarised</span>}
      </div>
    </Tooltip>
  );
}
