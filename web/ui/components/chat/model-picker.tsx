"use client";

import { Check, ChevronDown, Cpu, Loader2, ShieldOff } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import type { ModelInfo, ModelState } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Badge } from "../ui";

interface Props {
  models: ModelInfo[];
  selected: string | null;
  state: ModelState | null;
  onSelect: (id: string) => void;
}

export function ModelPicker({ models, selected, state, onSelect }: Props) {
  const current = models.find((m) => m.id === selected);
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <button className="group inline-flex h-9 items-center gap-2 rounded-lg px-2.5 text-[15px] font-medium text-foreground transition-colors hover:bg-surface-3 focus:outline-none data-[state=open]:bg-surface-3">
          {current?.name ?? "Choose a model"}
          <ChevronDown className="h-4 w-4 text-subtle transition-transform group-data-[state=open]:rotate-180" />
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content
          align="start"
          sideOffset={6}
          className="z-50 w-[360px] rounded-xl border border-border-strong bg-surface-2 p-1.5 shadow-2xl"
        >
          <div className="px-2.5 pt-1.5 pb-2 text-[11px] font-medium uppercase tracking-wider text-subtle">Models on this PC</div>
          {models.map((m) => {
            const isLoaded = state?.model === m.id && state.status === "ready";
            const isLoading = state?.model === m.id && state.status === "loading";
            return (
              <DropdownMenu.Item
                key={m.id}
                onSelect={() => onSelect(m.id)}
                className="flex cursor-pointer items-start gap-3 rounded-lg px-2.5 py-2.5 outline-none data-[highlighted]:bg-surface-3"
              >
                <div className={cn(
                  "mt-0.5 flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border",
                  m.uncensored ? "border-violet/30 bg-violet/10" : "border-accent/30 bg-accent/10",
                )}>
                  {m.uncensored ? <ShieldOff className="h-4 w-4 text-[#b9a3ff]" /> : <Cpu className="h-4 w-4 text-[#7cb7ff]" />}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="text-sm font-medium text-foreground">{m.name}</span>
                    {isLoaded && <Badge tone="green">Loaded</Badge>}
                    {isLoading && <Badge tone="amber"><Loader2 className="h-3 w-3 animate-spin" />Loading</Badge>}
                  </div>
                  <div className="mt-0.5 text-xs text-muted">{m.params} · {m.quant}</div>
                  <div className="mt-0.5 text-[11px] text-subtle">
                    ~{m.est_vram_gb.toFixed(0)} GB VRAM{m.est_ram_gb >= 8 ? ` + ${m.est_ram_gb.toFixed(0)} GB RAM` : ""}
                    {m.last_load_s ? ` · loads in ~${Math.round(m.last_load_s)}s` : ""}
                  </div>
                </div>
                {selected === m.id && <Check className="mt-1 h-4 w-4 text-foreground" />}
              </DropdownMenu.Item>
            );
          })}
          <div className="mx-2.5 mt-1 border-t border-border pt-2 pb-1 text-[11px] leading-relaxed text-subtle">
            Only one model fits on the GPU: choosing another unloads the current one first.
          </div>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}
