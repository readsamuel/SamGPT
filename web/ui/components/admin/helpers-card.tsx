"use client";

import { Cpu, Loader2, RotateCw } from "lucide-react";
import { useState } from "react";
import { api, type Settings } from "@/lib/api";
import { fmtDuration, fmtGb, fmtNum } from "@/lib/utils";
import { useLive } from "../live-provider";
import { Badge, Button, Card, StatusDot, Switch } from "../ui";
import { ErrorBox } from "./models-panel";

const THREADS = [2, 4, 6, 8];

export function HelpersCard({ settings, onSettings }: { settings: Settings | null; onSettings: (s: Settings) => void }) {
  const { helpers: h } = useLive();
  const [busy, setBusy] = useState(false);

  const put = async (patch: Partial<Settings>) => {
    setBusy(true);
    try { onSettings(await api<Settings>("/settings", { method: "PUT", json: patch })); } finally { setBusy(false); }
  };
  const restart = async () => {
    setBusy(true);
    try { await api("/helpers/restart", { method: "POST" }); } finally { setBusy(false); }
  };

  const status = h?.status ?? "stopped";
  const tone = status === "ready" ? "green" : status === "loading" ? "amber" : status === "error" ? "red" : "gray";
  const e = h?.stats.embed, c = h?.stats.complete;

  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-border p-5">
        <div>
          <div className="flex items-center gap-2">
            <StatusDot tone={tone} pulse={status === "loading" || !!h?.running} />
            <h3 className="font-semibold tracking-tight">CPU helpers</h3>
            <Badge>no VRAM</Badge>
          </div>
          <p className="mt-1 max-w-xl text-sm text-muted">
            Two small models on the processor, next to whichever model is on the GPU. Their background jobs wait
            until a reply has finished, so they don&apos;t slow it down.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <Button size="sm" variant="ghost" onClick={restart} disabled={busy || !settings?.helpers_enabled}>
            <RotateCw className="h-3.5 w-3.5" /> Restart
          </Button>
          <Switch checked={!!settings?.helpers_enabled} disabled={busy || !settings}
            onCheckedChange={(v) => put({ helpers_enabled: v })} />
        </div>
      </div>

      {h?.error && status === "error" && <div className="border-b border-border px-5 py-3"><ErrorBox text={h.error} /></div>}

      <div className="grid gap-px bg-border sm:grid-cols-2">
        {(h?.models ?? []).map((m) => (
          <div key={m.name} className="bg-surface p-5">
            <div className="text-[11px] font-medium uppercase tracking-wider text-subtle">{m.role}</div>
            <div className="mt-1 font-medium">{m.name} <span className="font-mono text-xs text-subtle">{m.quant} · {m.size_gb} GB</span></div>
            <p className="mt-1 text-[13px] text-muted">{m.does}</p>
            <div className="mt-3 font-mono text-xs text-muted">
              {m.role === "Embeddings"
                ? `${fmtNum(e?.count)} jobs · ${e?.count ? `${Math.round((e.seconds / e.count) * 1000)} ms avg` : "—"}`
                : `${fmtNum(c?.count)} jobs · ${c?.count ? `${(c.seconds / c.count).toFixed(1)} s avg` : "—"}${c?.seconds ? ` · ${(c.tokens / c.seconds).toFixed(0)} tok/s` : ""}`}
            </div>
          </div>
        ))}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-border px-5 py-3 text-xs text-muted">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-1">
          <span className="inline-flex items-center gap-1.5"><Cpu className="h-3.5 w-3.5" />
            {status === "ready" ? `ready${h?.load_seconds ? ` (loaded in ${fmtDuration(h.load_seconds)})` : ""}` : status}
          </span>
          {h?.process && <span className="font-mono">{fmtGb(h.process.rss_gb)} RAM · {h.process.threads} threads</span>}
          {h?.running ? <span className="inline-flex items-center gap-1.5"><Loader2 className="h-3 w-3 animate-spin" /> {h.running}</span>
            : h?.queued ? <span>{h.queued} waiting</span> : null}
        </div>
        <div className="flex items-center gap-2">
          <span>CPU threads</span>
          <div className="flex gap-1">
            {THREADS.map((t) => (
              <button key={t} disabled={busy || !settings} onClick={() => put({ helper_threads: t })}
                className={`rounded-md border px-2 py-0.5 font-mono transition-colors ${settings?.helper_threads === t
                  ? "border-accent bg-accent/15 text-foreground" : "border-border-strong bg-surface-2 text-muted hover:text-foreground"}`}>
                {t}
              </button>
            ))}
          </div>
        </div>
      </div>
    </Card>
  );
}
