"use client";

// Small building blocks shared across the app, in a Vercel-like style.
import { Switch as RSwitch, Tooltip as RTooltip } from "radix-ui";
import { cn } from "@/lib/utils";
import type { ModelState } from "@/lib/api";

type ButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "secondary" | "ghost" | "danger";
  size?: "sm" | "md" | "icon";
};

export function Button({ variant = "secondary", size = "md", className, ...props }: ButtonProps) {
  return (
    <button
      className={cn(
        "inline-flex items-center justify-center gap-2 rounded-lg font-medium transition-colors select-none",
        "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 disabled:pointer-events-none disabled:opacity-40",
        size === "sm" && "h-8 px-3 text-[13px]",
        size === "md" && "h-9 px-4 text-sm",
        size === "icon" && "h-8 w-8",
        variant === "primary" && "bg-foreground text-background hover:bg-white/85",
        variant === "secondary" && "border border-border-strong bg-surface-2 text-foreground hover:bg-surface-3",
        variant === "ghost" && "text-muted hover:bg-surface-3 hover:text-foreground",
        variant === "danger" && "border border-danger/40 bg-danger/10 text-[#ff8a8e] hover:bg-danger/20",
        className,
      )}
      {...props}
    />
  );
}

export function Tooltip({ label, children, side = "top" }: { label: React.ReactNode; children: React.ReactNode; side?: "top" | "bottom" | "left" | "right" }) {
  return (
    <RTooltip.Root delayDuration={250}>
      <RTooltip.Trigger asChild>{children}</RTooltip.Trigger>
      <RTooltip.Portal>
        <RTooltip.Content
          side={side}
          sideOffset={6}
          className="z-50 rounded-md border border-border-strong bg-surface-2 px-2 py-1 text-xs text-foreground shadow-xl animate-in fade-in"
        >
          {label}
        </RTooltip.Content>
      </RTooltip.Portal>
    </RTooltip.Root>
  );
}

export function TooltipProvider({ children }: { children: React.ReactNode }) {
  return <RTooltip.Provider>{children}</RTooltip.Provider>;
}

export function Badge({ children, tone = "neutral", className }: { children: React.ReactNode; tone?: "neutral" | "blue" | "green" | "amber" | "red" | "violet"; className?: string }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium leading-4",
        tone === "neutral" && "border-border-strong bg-surface-2 text-muted",
        tone === "blue" && "border-accent/30 bg-accent/10 text-[#7cb7ff]",
        tone === "green" && "border-success/30 bg-success/10 text-[#62c073]",
        tone === "amber" && "border-warning/30 bg-warning/10 text-[#ffc961]",
        tone === "red" && "border-danger/30 bg-danger/10 text-[#ff8a8e]",
        tone === "violet" && "border-violet/30 bg-violet/10 text-[#b9a3ff]",
        className,
      )}
    >
      {children}
    </span>
  );
}

export function StatusDot({ tone, pulse }: { tone: "green" | "amber" | "red" | "gray" | "blue" | "violet"; pulse?: boolean }) {
  const color = { green: "bg-success", amber: "bg-warning", red: "bg-danger", gray: "bg-subtle", blue: "bg-accent", violet: "bg-violet" }[tone];
  return (
    <span className="relative inline-flex h-2 w-2">
      {pulse && <span className={cn("absolute inset-0 rounded-full opacity-60 animate-ping", color)} />}
      <span className={cn("relative inline-flex h-2 w-2 rounded-full", color)} />
    </span>
  );
}

export function Switch({ checked, onCheckedChange, disabled }: { checked: boolean; onCheckedChange: (v: boolean) => void; disabled?: boolean }) {
  return (
    <RSwitch.Root
      checked={checked}
      onCheckedChange={onCheckedChange}
      disabled={disabled}
      className="relative h-5 w-9 shrink-0 rounded-full border border-border-strong bg-surface-3 transition-colors data-[state=checked]:border-accent data-[state=checked]:bg-accent-strong disabled:opacity-40"
    >
      <RSwitch.Thumb className="block h-4 w-4 translate-x-0.5 rounded-full bg-white shadow transition-transform data-[state=checked]:translate-x-[17px]" />
    </RSwitch.Root>
  );
}

export function Card({ className, children }: { className?: string; children: React.ReactNode }) {
  return <div className={cn("rounded-xl border border-border bg-surface", className)}>{children}</div>;
}

export function Kbd({ children }: { children: React.ReactNode }) {
  return <kbd className="rounded border border-border-strong bg-surface-2 px-1.5 font-mono text-[10px] text-muted">{children}</kbd>;
}

/** How the model's state should be shown: a dot colour, a label and whether it's busy. */
export function describeState(state: ModelState | null, connected: boolean, names: Record<string, string>) {
  if (!connected || !state) return { tone: "gray" as const, label: "Server offline", busy: false };
  const name = state.model ? names[state.model] ?? state.model : "";
  switch (state.status) {
    case "loading": return { tone: "amber" as const, label: `Loading ${name}`, busy: true };
    case "unloading": return { tone: "amber" as const, label: `Unloading ${name}`, busy: true };
    case "error": return { tone: "red" as const, label: "Model error", busy: false };
    case "ready": return state.active
      ? { tone: "violet" as const, label: `${name} · generating`, busy: true }
      : { tone: "green" as const, label: `${name} · ready`, busy: false };
    default: return { tone: "gray" as const, label: "No model loaded", busy: false };
  }
}
