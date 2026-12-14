"use client";

import { AlertTriangle, Brain, BookMarked, ChevronRight, CloudSun, FileText, Globe, Link2, RotateCcw, Search, Sparkles } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useState } from "react";
import type { Message, ToolUse } from "@/lib/api";
import { cn, fmtNum } from "@/lib/utils";
import { CopyButton, Markdown } from "./markdown";
import { Tooltip } from "../ui";

function Thinking({ text, live, seconds }: { text: string; live: boolean; seconds?: number }) {
  const [open, setOpen] = useState(false);
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  return (
    <div className="mb-3">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="group inline-flex items-center gap-1.5 rounded-md py-1 text-[13px] text-muted transition-colors hover:text-foreground"
      >
        <Brain className={cn("h-3.5 w-3.5", live && "text-violet")} />
        {live ? (
          <span className="shimmer-text font-medium">Thinking…</span>
        ) : (
          <span>{seconds ? `Thought for ${Math.max(1, Math.round(seconds))}s` : "Thought process"}</span>
        )}
        <span className="text-subtle">· {fmtNum(words)} words</span>
        <ChevronRight className={cn("h-3.5 w-3.5 transition-transform", open && "rotate-90")} />
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: "auto", opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            <div className="mt-1 max-h-80 overflow-y-auto whitespace-pre-wrap border-l-2 border-violet/30 pl-4 text-[13.5px] leading-relaxed text-muted">
              {text.trim()}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

const TOOL_ICON: Record<string, typeof Globe> = { web_search: Search, read_webpage: FileText, weather: CloudSun };

/** The web lookups behind a reply: what it searched and read, then the pages it drew on. */
function WebActivity({ tools, live }: { tools: ToolUse[]; live: boolean }) {
  const [open, setOpen] = useState(false);
  const sources = Array.from(new Map(tools.flatMap((t) => t.sources ?? []).filter((s) => s.url).map((s) => [s.url, s])).values());
  const host = (u: string) => { try { return new URL(u).hostname.replace(/^www\./, ""); } catch { return u; } };
  return (
    <div className="mb-3 space-y-1.5">
      {tools.map((t, i) => {
        const Icon = TOOL_ICON[t.name] ?? Globe;
        const running = live && t.ok === undefined;
        return (
          <div key={i} className="flex items-center gap-2 text-[13px] text-muted">
            <Icon className={cn("h-3.5 w-3.5 shrink-0", running ? "text-cyan" : t.ok === false ? "text-warning" : "text-subtle")} />
            <span className={cn("min-w-0 truncate", running && "shimmer-text")}>{t.label}</span>
            {t.ok === false && <span className="shrink-0 text-[12px] text-warning/80">· didn't work</span>}
            {t.ok && t.summary && <span className="shrink-0 text-[12px] text-subtle">· {t.summary}</span>}
          </div>
        );
      })}
      {sources.length > 0 && !live && (
        <div>
          <button type="button" onClick={() => setOpen((o) => !o)}
            className="inline-flex items-center gap-1.5 text-[12.5px] text-subtle transition-colors hover:text-muted">
            <Link2 className="h-3.5 w-3.5" /> {sources.length} {sources.length === 1 ? "source" : "sources"}
            <ChevronRight className={cn("h-3 w-3 transition-transform", open && "rotate-90")} />
          </button>
          {open && (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {sources.map((s) => (
                <a key={s.url} href={s.url} target="_blank" rel="noreferrer noopener" title={s.title}
                  className="max-w-[260px] truncate rounded-md border border-border bg-surface-2 px-2 py-1 text-[12px] text-muted transition-colors hover:border-border-strong hover:text-foreground">
                  <span className="text-subtle">{host(s.url)}</span> · {s.title || s.url}
                </a>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

interface Props {
  message: Message;
  modelName?: string;
  streaming?: boolean;
  phase?: "thinking" | "generating" | "loading" | "queued" | null;
  statusText?: string | null;
  thinkingSeconds?: number;
  onRegenerate?: () => void;
}

export function MessageView({ message, modelName, streaming, phase, statusText, thinkingSeconds, onRegenerate }: Props) {
  if (message.role === "user") {
    return (
      <motion.div initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="flex justify-end">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-surface-3 px-4 py-2.5 text-[15px] leading-relaxed text-foreground">
          {message.content}
        </div>
      </motion.div>
    );
  }

  const empty = !message.content && !message.reasoning;
  const s = message.stats;
  return (
    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="group flex gap-4">
      <div className={cn(
        "mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-border-strong bg-gradient-to-br from-cyan/20 via-accent/20 to-violet/30",
        streaming && "shadow-[0_0_18px_rgba(50,145,255,0.35)]",
      )}>
        <Sparkles className="h-3.5 w-3.5 text-foreground" />
      </div>
      <div className="min-w-0 flex-1 pt-0.5">
        {message.reasoning ? (
          <Thinking text={message.reasoning} live={!!streaming && phase === "thinking"} seconds={thinkingSeconds} />
        ) : null}
        {message.tools && message.tools.length > 0 && <WebActivity tools={message.tools} live={!!streaming} />}
        {empty && streaming && (!message.tools?.length || message.tools.every((t) => t.ok !== undefined)) && (
          <div className="flex h-7 items-center gap-2 text-[13px] text-muted">
            <span className="flex gap-1">
              {[0, 1, 2].map((i) => (
                <span key={i} className="h-1.5 w-1.5 animate-pulse-dot rounded-full bg-muted" style={{ animationDelay: `${i * 0.18}s` }} />
              ))}
            </span>
            <span className="shimmer-text">{statusText ?? "Working…"}</span>
          </div>
        )}
        {message.content && <Markdown text={message.content} />}
        {streaming && message.content && phase === "generating" && (
          <span className="ml-0.5 inline-block h-4 w-[7px] translate-y-0.5 animate-pulse bg-foreground/70" />
        )}
        {message.error && (
          <div className="mt-2 flex items-start gap-2 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[13px] text-[#ff8a8e]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{message.error}</span>
          </div>
        )}
        {!streaming && !empty && (
          <div className="mt-3 flex flex-wrap items-center gap-3 text-xs text-subtle opacity-70 transition-opacity group-hover:opacity-100">
            {message.content && <CopyButton text={message.content} />}
            {onRegenerate && (
              <Tooltip label="Ask again">
                <button type="button" onClick={onRegenerate} className="inline-flex items-center gap-1.5 text-muted hover:text-foreground">
                  <RotateCcw className="h-3.5 w-3.5" /> Retry
                </button>
              </Tooltip>
            )}
            {message.stopped && <span className="text-warning/80">Stopped</span>}
            {message.memories && message.memories.length > 0 && (
              <Tooltip label={<div className="max-w-xs space-y-1 py-0.5">{message.memories.map((m) => <div key={m}>{m}</div>)}</div>}>
                <span className="inline-flex cursor-default items-center gap-1.5 text-[#b9a3ff]">
                  <BookMarked className="h-3.5 w-3.5" /> {message.memories.length} {message.memories.length === 1 ? "memory" : "memories"}
                </span>
              </Tooltip>
            )}
            <span className="font-mono text-[11px]">
              {[modelName, s?.tokens_per_second ? `${s.tokens_per_second} tok/s` : null,
                s ? `${fmtNum(s.completion_tokens)} tokens` : null].filter(Boolean).join(" · ")}
            </span>
          </div>
        )}
      </div>
    </motion.div>
  );
}
