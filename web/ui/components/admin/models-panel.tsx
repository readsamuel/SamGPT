"use client";

import { AlertTriangle, CheckCircle2, Loader2, Play, Power, RotateCw, Save } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, type ConfigField, type ModelInfo, type Settings } from "@/lib/api";
import { cn, fmtDuration, fmtGb, timeAgo } from "@/lib/utils";
import { useLive } from "../live-provider";
import { Badge, Button, Card, StatusDot } from "../ui";
import { HelpersCard } from "./helpers-card";
import { Meter } from "./overview";

function useTick(active: boolean) {
  const [, set] = useState(0);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => set((n) => n + 1), 500);
    return () => clearInterval(id);
  }, [active]);
}

export function ModelsPanel({ settings, onSettings }: { settings: Settings | null; onSettings: (s: Settings) => void }) {
  const { models, state, system } = useLive();
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useTick(state?.status === "loading");

  const unload = async () => {
    setBusy(true); setError(null);
    try { await api("/models/unload", { method: "POST" }); } catch (e) { setError((e as Error).message); }
    setBusy(false);
  };

  const setStartup = async (id: string | null) => {
    onSettings(await api<Settings>("/settings", { method: "PUT", json: { startup_model: id } }));
  };

  const u = state?.last_unload;
  const g = system?.gpu;

  return (
    <div className="space-y-4">
      {error && <ErrorBox text={error} />}

      <Card className="p-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="text-sm font-medium">GPU memory</div>
            <div className="mt-0.5 text-xs text-muted">
              Only one model runs at a time. Loading another one unloads the current one first and checks the memory was freed.
            </div>
          </div>
          <div className="flex items-center gap-3">
            <span className="font-mono text-xs text-muted">{fmtGb(g?.vram_used_gb)} / {fmtGb(g?.vram_total_gb, 0)}</span>
            <Button variant="danger" size="sm" onClick={unload} disabled={busy || !state || state.status === "idle"}>
              <Power className="h-3.5 w-3.5" /> Unload
            </Button>
          </div>
        </div>
        <Meter className="mt-3" value={g?.vram_used_gb} max={g?.vram_total_gb} tone="violet" />
        {u && (
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-muted">
            {u.verified ? <CheckCircle2 className="h-3.5 w-3.5 text-success" /> : <AlertTriangle className="h-3.5 w-3.5 text-warning" />}
            Last unload: {models.find((m) => m.id === u.model)?.name ?? u.model} {u.how}
            {u.freed_gb != null && <>, freed {fmtGb(u.freed_gb)}</>} in {u.seconds.toFixed(1)}s
            {u.verified ? " · memory release verified" : " · memory not confirmed free"}
            <span className="text-subtle">({u.reason}, {timeAgo(u.t)})</span>
          </div>
        )}
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        {models.map((m) => (
          <ModelCard key={m.id} model={m} startup={settings?.startup_model === m.id} onStartup={(on) => setStartup(on ? m.id : null)} onError={setError} />
        ))}
      </div>

      <HelpersCard settings={settings} onSettings={onSettings} />

      <Card className="flex items-center justify-between p-4">
        <div>
          <div className="text-sm font-medium">Load on startup</div>
          <div className="mt-0.5 text-xs text-muted">
            {settings?.startup_model
              ? `${models.find((m) => m.id === settings.startup_model)?.name ?? settings.startup_model} loads when the PC starts.`
              : "No model is loaded when the PC starts. The first message loads one."}
          </div>
        </div>
        <Button size="sm" variant="ghost" disabled={!settings?.startup_model} onClick={() => setStartup(null)}>Don&apos;t load anything</Button>
      </Card>
    </div>
  );
}

function ModelCard({ model: m, startup, onStartup, onError }: { model: ModelInfo; startup: boolean; onStartup: (on: boolean) => void; onError: (e: string | null) => void }) {
  const { state, refreshModels } = useLive();
  const [values, setValues] = useState<Record<string, number>>(m.values);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [refused, setRefused] = useState<string | null>(null);
  useEffect(() => setValues(m.values), [m.values]);

  const isCurrent = state?.model === m.id;
  const loading = isCurrent && state?.status === "loading";
  const ready = isCurrent && state?.status === "ready";
  const dirty = m.config.some((f) => values[f.key] !== m.values[f.key]);
  const running = isCurrent && state?.config ? state.config : null;
  const needsReload = useMemo(
    () => !!running && m.config.some((f) => f.reload && running[f.key] !== values[f.key]),
    [running, values, m.config],
  );
  const elapsed = loading && state?.load_started ? Date.now() / 1000 - state.load_started : 0;
  const expected = state?.expected_load_s ?? m.last_load_s;

  const load = async (force = false) => {
    onError(null);
    setRefused(null);
    try {
      await api(`/models/${m.id}/load`, { method: "POST", json: { config: values, force } });
      setSaved(false);
      refreshModels();
    } catch (e) {
      setRefused((e as Error).message);
    }
  };

  const save = async () => {
    setSaving(true);
    try {
      await api<Settings>("/settings", { method: "PUT", json: { model_config: { [m.id]: values } } });
      await refreshModels();
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch (e) { onError((e as Error).message); }
    setSaving(false);
  };

  return (
    <Card className={cn("flex flex-col", isCurrent && state?.status !== "idle" && "border-border-strong")}>
      <div className="flex items-start justify-between gap-4 border-b border-border p-5">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <StatusDot tone={ready ? "green" : loading ? "amber" : isCurrent && state?.status === "error" ? "red" : "gray"} pulse={loading} />
            <h3 className="truncate font-semibold tracking-tight">{m.name}</h3>
          </div>
          <p className="mt-1 text-sm text-muted">{m.tagline}</p>
          <div className="mt-3 flex flex-wrap gap-1.5">
            <Badge>{m.params}</Badge>
            <Badge>{m.quant}</Badge>
            <Badge tone="blue">{m.backend}</Badge>
            {m.viz.experts > 0 && <Badge tone="violet">MoE {m.viz.active_experts}/{m.viz.experts}</Badge>}
            {m.uncensored && <Badge tone="amber">abliterated</Badge>}
          </div>
        </div>
        <div className="flex shrink-0 flex-col items-end gap-2">
          {ready ? (
            needsReload
              ? <Button size="sm" variant="primary" onClick={() => load()}><RotateCw className="h-3.5 w-3.5" /> Reload to apply</Button>
              : <Badge tone="green">Loaded</Badge>
          ) : loading ? (
            <Badge tone="amber"><Loader2 className="h-3 w-3 animate-spin" /> Loading</Badge>
          ) : (
            <Button size="sm" variant="primary" onClick={() => load()} disabled={state?.status === "loading" || state?.status === "unloading"}>
              <Play className="h-3.5 w-3.5" /> Load
            </Button>
          )}
          <label className="flex cursor-pointer items-center gap-1.5 text-[11px] text-muted">
            <input type="radio" name="startup" checked={startup} onChange={() => onStartup(true)} className="accent-[#0070f3]" />
            Load on startup
          </label>
        </div>
      </div>

      {loading && (
        <div className="border-b border-border px-5 py-3">
          <div className="mb-1.5 flex justify-between text-xs text-muted">
            <span>Loading weights into memory…</span>
            <span className="font-mono">{fmtDuration(elapsed)}{expected ? ` / ~${fmtDuration(expected)}` : ""}</span>
          </div>
          <Meter value={expected ? Math.min(elapsed, expected * 0.97) : 0} max={expected ?? 1} tone="amber" />
        </div>
      )}
      {refused && (
        <div className="space-y-2 border-b border-border px-5 py-3">
          <ErrorBox text={refused} />
          {/GPU memory|RAM/.test(refused) && (
            <div className="flex justify-end gap-2">
              <Button size="sm" variant="ghost" onClick={() => setRefused(null)}>Dismiss</Button>
              <Button size="sm" variant="danger" onClick={() => load(true)}>Load anyway</Button>
            </div>
          )}
        </div>
      )}
      {isCurrent && state?.status === "error" && state.error && (
        <div className="border-b border-border px-5 py-3"><ErrorBox text={state.error} /></div>
      )}

      <div className="grid grid-cols-3 gap-4 border-b border-border px-5 py-3 text-xs">
        <Mini k="VRAM (est.)" v={ready && state?.vram_model_gb ? fmtGb(state.vram_model_gb) : `~${m.est_vram_gb} GB`} />
        <Mini k="RAM (est.)" v={`~${m.est_ram_gb} GB`} />
        <Mini k="Last load" v={m.last_load_s ? fmtDuration(m.last_load_s) : "—"} />
      </div>

      <div className="flex-1 space-y-4 p-5">
        {m.config.map((f) => (
          <Field key={f.key} field={f} value={values[f.key] ?? f.default} running={running?.[f.key]}
            onChange={(v) => setValues((x) => ({ ...x, [f.key]: v }))} />
        ))}
      </div>

      <div className="flex items-center justify-between gap-2 border-t border-border px-5 py-3">
        <p className="text-[11px] text-subtle">
          {needsReload ? "Some changes only take effect after a reload." : "Fields marked ↻ need a reload to take effect."}
        </p>
        <div className="flex gap-2">
          {dirty && <Button size="sm" variant="ghost" onClick={() => setValues(m.values)}>Reset</Button>}
          <Button size="sm" onClick={save} disabled={!dirty || saving}>
            {saved ? <CheckCircle2 className="h-3.5 w-3.5 text-success" /> : <Save className="h-3.5 w-3.5" />} {saved ? "Saved" : "Save"}
          </Button>
        </div>
      </div>
    </Card>
  );
}

function Field({ field: f, value, running, onChange }: { field: ConfigField; value: number; running?: number; onChange: (v: number) => void }) {
  const changedFromRunning = f.reload && running != null && running !== value;
  return (
    <div>
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <label className="text-[13px] text-foreground">
          {f.label} {f.reload && <span className="text-subtle" title="Needs a reload">↻</span>}
        </label>
        <span className={cn("font-mono text-xs", changedFromRunning ? "text-warning" : "text-muted")}>
          {f.type === "float" ? value.toFixed(2) : value.toLocaleString()}
          {changedFromRunning && <span className="text-subtle"> (running {running})</span>}
        </span>
      </div>
      {f.type === "select" ? (
        <div className="flex flex-wrap gap-1">
          {(f.options ?? []).map((o) => (
            <button key={o} onClick={() => onChange(o)}
              className={cn("rounded-md border px-2.5 py-1 font-mono text-xs transition-colors",
                o === value ? "border-accent bg-accent/15 text-foreground" : "border-border-strong bg-surface-2 text-muted hover:text-foreground")}>
              {o.toLocaleString()}
            </button>
          ))}
        </div>
      ) : (
        <input
          type="range" min={f.min} max={f.max} step={f.step ?? (f.type === "float" ? 0.05 : 1)} value={value}
          onChange={(e) => onChange(f.type === "float" ? parseFloat(e.target.value) : parseInt(e.target.value))}
          className="h-1.5 w-full cursor-pointer accent-[#3291ff]"
        />
      )}
      {f.help && <p className="mt-1 text-[11px] text-subtle">{f.help}</p>}
    </div>
  );
}

function Mini({ k, v }: { k: string; v: string }) {
  return <div><div className="text-subtle">{k}</div><div className="mt-0.5 font-mono text-foreground">{v}</div></div>;
}

export function ErrorBox({ text }: { text: string }) {
  return (
    <div className="flex items-start gap-2 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[13px] text-[#ff8a8e]">
      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" /> <span className="whitespace-pre-wrap">{text}</span>
    </div>
  );
}
