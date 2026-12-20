"use client";

import { ArrowLeft, Bot, MessageSquare, Users } from "lucide-react";
import Link from "next/link";
import { Tabs } from "radix-ui";
import { useEffect, useMemo, useState } from "react";
import { api, type ActivityEvent, type Settings } from "@/lib/api";
import { clockTime, cn, timeAgo } from "@/lib/utils";
import { useLive } from "../live-provider";
import { PowerButton } from "../power-control";
import { Logo } from "../sidebar";
import { Badge, Card, StatusDot, describeState } from "../ui";
import { MemoryPanel } from "./memory-panel";
import { ModelsPanel } from "./models-panel";
import { Overview } from "./overview";
import { PerfPanel } from "./perf-panel";
import { RobotsPanel } from "./robots-panel";
import { SettingsPanel } from "./settings-panel";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "models", label: "Models" },
  { id: "memory", label: "Memory" },
  { id: "performance", label: "Performance" },
  { id: "settings", label: "Settings" },
  { id: "robots", label: "Robots" },
  { id: "activity", label: "Activity" },
];

export function AdminApp() {
  const { state, connected, models, shutdown } = useLive();
  const [tab, setTab] = useState("overview");
  const [settings, setSettings] = useState<Settings | null>(null);
  const names = useMemo(() => Object.fromEntries(models.map((m) => [m.id, m.name])), [models]);
  const d = describeState(state, connected, names);

  useEffect(() => {
    const fromHash = () => {
      const h = window.location.hash.slice(1);
      if (TABS.some((t) => t.id === h)) setTab(h);
    };
    fromHash();
    window.addEventListener("hashchange", fromHash);
    return () => window.removeEventListener("hashchange", fromHash);
  }, []);
  useEffect(() => {
    if (connected) api<Settings>("/settings").then(setSettings).catch(() => {});
  }, [connected]);

  const change = (t: string) => {
    setTab(t);
    window.history.replaceState(null, "", `#${t}`);
  };

  return (
    <div className="h-full overflow-y-auto">
      <Tabs.Root value={tab} onValueChange={change}>
        <header className="sticky top-0 z-30 border-b border-border bg-background/80 backdrop-blur-md">
          <div className="mx-auto flex h-14 max-w-6xl items-center gap-3 px-6">
            <Link href="/" className="flex items-center gap-2"><Logo /></Link>
            <span className="text-border-strong">/</span>
            <span className="text-sm font-medium">Admin</span>
            <div className="ml-3 hidden items-center gap-2 rounded-full border border-border bg-surface px-3 py-1 text-xs text-muted sm:inline-flex">
              <StatusDot tone={d.tone} pulse={d.busy} /> {d.label}
            </div>
            <div className="ml-auto"><PowerButton /></div>
            <Link href="/agent" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-[13px] text-muted transition-colors hover:bg-surface-3 hover:text-foreground">
              <Bot className="h-3.5 w-3.5" /> Agent
            </Link>
            <Link href="/roundtable" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-[13px] text-muted transition-colors hover:bg-surface-3 hover:text-foreground">
              <Users className="h-3.5 w-3.5" /> Roundtable
            </Link>
            <Link href="/" className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border-strong bg-surface-2 px-3 text-[13px] text-foreground transition-colors hover:bg-surface-3">
              <MessageSquare className="h-3.5 w-3.5" /> Chat
            </Link>
          </div>
          <Tabs.List className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-4">
            {TABS.map((t) => (
              <Tabs.Trigger key={t.id} value={t.id}
                className="relative px-3 pt-1 pb-3 text-[13px] text-muted transition-colors hover:text-foreground data-[state=active]:text-foreground data-[state=active]:after:absolute data-[state=active]:after:inset-x-2 data-[state=active]:after:bottom-0 data-[state=active]:after:h-0.5 data-[state=active]:after:rounded-full data-[state=active]:after:bg-foreground">
                {t.label}
              </Tabs.Trigger>
            ))}
          </Tabs.List>
        </header>

        <main className="mx-auto max-w-6xl px-6 py-8">
          {!connected && !shutdown && (
            <div className="mb-4 rounded-lg border border-warning/30 bg-warning/10 px-3 py-2 text-[13px] text-[#ffc961]">
              Can&apos;t reach the model server. It may be starting up. Retrying…
            </div>
          )}
          <Tabs.Content value="overview"><Title t="Overview" s="Live readings from the PC, every 2 seconds." /><Overview /></Tabs.Content>
          <Tabs.Content value="models"><Title t="Models" s="Load, unload and configure the model on the GPU, and the helpers on the CPU." /><ModelsPanel settings={settings} onSettings={setSettings} /></Tabs.Content>
          <Tabs.Content value="memory"><Title t="Memory" s="What the models know about you, and where they learned it." /><MemoryPanel settings={settings} onSettings={setSettings} /></Tabs.Content>
          <Tabs.Content value="performance"><Title t="Performance" s="How fast each model has been answering." /><PerfPanel /></Tabs.Content>
          <Tabs.Content value="settings"><Title t="Settings" s="Saved on the PC in web/data/settings.json." /><SettingsPanel settings={settings} onSettings={setSettings} /></Tabs.Content>
          <Tabs.Content value="robots"><Title t="Robots" s="Desk robots calling the deskbot endpoint, live: who's connected and what's being said." /><RobotsPanel /></Tabs.Content>
          <Tabs.Content value="activity"><Title t="Activity" s="Loads, unloads, errors and restarts." /><Activity /></Tabs.Content>
        </main>
      </Tabs.Root>
      <div className="pb-6 text-center">
        <Link href="/" className="inline-flex items-center gap-1 text-xs text-subtle hover:text-muted"><ArrowLeft className="h-3 w-3" /> Back to chat</Link>
      </div>
    </div>
  );
}

function Title({ t, s }: { t: string; s: string }) {
  return (
    <div className="mb-6">
      <h1 className="text-2xl font-semibold tracking-tight">{t}</h1>
      <p className="mt-1 text-sm text-muted">{s}</p>
    </div>
  );
}

const KIND_TONE: Record<string, "neutral" | "blue" | "green" | "amber" | "red" | "violet"> = {
  loading: "amber", loaded: "green", unloading: "amber", unloaded: "neutral",
  error: "red", crash: "red", warning: "amber", server: "blue", memory: "violet",
};

function Activity() {
  const { state } = useLive();
  const [events, setEvents] = useState<ActivityEvent[] | null>(null);
  const key = `${state?.status}-${state?.model}-${state?.last_unload?.t}`;
  useEffect(() => {
    api<ActivityEvent[]>("/activity").then(setEvents).catch(() => {});
  }, [key]);

  if (!events) return <Card className="p-8 text-center text-sm text-muted">Loading…</Card>;
  return (
    <Card className="divide-y divide-border">
      {events.length === 0 && <div className="p-8 text-center text-sm text-subtle">Nothing has happened yet.</div>}
      {events.map((e, i) => (
        <div key={i} className="flex items-start gap-4 px-4 py-3 text-[13px]">
          <span className="w-20 shrink-0 font-mono text-xs text-subtle" title={new Date(e.t * 1000).toLocaleString()}>{clockTime(e.t)}</span>
          <Badge tone={KIND_TONE[e.kind] ?? "neutral"} className="w-20 shrink-0 justify-center">{e.kind}</Badge>
          <span className={cn("min-w-0 flex-1 break-words", (e.kind === "error" || e.kind === "crash") && "text-[#ff8a8e]")}>{e.message}</span>
          <span className="hidden shrink-0 text-xs text-subtle sm:block">{timeAgo(e.t)}</span>
        </div>
      ))}
    </Card>
  );
}
