"use client";

import { ArrowUp, Brain, Globe, Square } from "lucide-react";
import { useEffect, useRef } from "react";
import { cn } from "@/lib/utils";
import { Kbd, Tooltip } from "../ui";

const LEVEL_LABEL: Record<string, string> = { off: "Off", on: "On", low: "Low", high: "High", xhigh: "Max" };

interface Props {
  value: string;
  onChange: (v: string) => void;
  onSend: () => void;
  onStop: () => void;
  streaming: boolean;
  disabled?: boolean;
  placeholder: string;
  reasoningLevels: string[];
  reasoning: string;
  onReasoning: (v: string) => void;
  web?: { on: boolean; set: (v: boolean) => void } | null;   // null: this model can't use the web
  autoFocus?: boolean;
  footer?: React.ReactNode;
}

export function Composer({ value, onChange, onSend, onStop, streaming, disabled, placeholder, reasoningLevels,
  reasoning, onReasoning, web, autoFocus, footer }: Props) {
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }, [value]);

  useEffect(() => {
    if (autoFocus) ref.current?.focus();
  }, [autoFocus]);

  const canSend = !!value.trim() && !disabled && !streaming;
  return (
    <div className="w-full">
      <div
        className={cn(
          "rounded-2xl border border-border-strong bg-surface-2/80 shadow-[0_8px_40px_rgba(0,0,0,0.5)] backdrop-blur transition-colors",
          "focus-within:border-[#3a3a3a]",
        )}
        onClick={() => ref.current?.focus()}
      >
        <textarea
          ref={ref}
          value={value}
          rows={1}
          disabled={disabled}
          onChange={(e) => onChange(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              if (canSend) onSend();
            }
          }}
          placeholder={placeholder}
          className="block max-h-60 w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[15px] leading-relaxed text-foreground placeholder:text-subtle focus:outline-none disabled:opacity-50"
        />
        <div className="flex items-center justify-between gap-2 px-3 pb-3">
          <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
            <Tooltip label="How much the model reasons before answering">
              <span className="mr-1 inline-flex items-center gap-1 text-xs text-subtle">
                <Brain className="h-3.5 w-3.5" /> Reasoning
              </span>
            </Tooltip>
            <div className="flex rounded-lg border border-border bg-surface p-0.5">
              {reasoningLevels.map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => onReasoning(lvl)}
                  className={cn(
                    "rounded-md px-2.5 py-1 text-xs transition-colors",
                    reasoning === lvl ? "bg-surface-3 text-foreground shadow-sm" : "text-subtle hover:text-muted",
                    reasoning === lvl && lvl !== "off" && "text-[#b9a3ff]",
                  )}
                >
                  {LEVEL_LABEL[lvl] ?? lvl}
                </button>
              ))}
            </div>
            {web && (
              <Tooltip label={web.on ? "Web on: the model can search the internet and read pages" : "Let the model search the internet"}>
                <button type="button" onClick={() => web.set(!web.on)} aria-pressed={web.on}
                  className={cn("ml-1.5 inline-flex h-[30px] items-center gap-1.5 rounded-lg border px-2.5 text-xs transition-colors",
                    web.on ? "border-cyan/40 bg-cyan/10 text-cyan" : "border-border bg-surface text-subtle hover:text-muted")}>
                  <Globe className="h-3.5 w-3.5" /> Web
                </button>
              </Tooltip>
            )}
          </div>
          <div className="flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
            <span className="hidden text-[11px] text-subtle sm:inline">
              <Kbd>⏎</Kbd> send · <Kbd>⇧⏎</Kbd> new line
            </span>
            {streaming ? (
              <Tooltip label="Stop generating">
                <button type="button" onClick={onStop}
                  className="flex h-8 w-8 items-center justify-center rounded-full bg-foreground text-background transition-transform hover:scale-105">
                  <Square className="h-3 w-3 fill-current" />
                </button>
              </Tooltip>
            ) : (
              <button type="button" onClick={onSend} disabled={!canSend} aria-label="Send"
                className="flex h-8 w-8 items-center justify-center rounded-full bg-foreground text-background transition-all hover:scale-105 disabled:scale-100 disabled:bg-surface-3 disabled:text-subtle">
                <ArrowUp className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>
      </div>
      {footer}
    </div>
  );
}
