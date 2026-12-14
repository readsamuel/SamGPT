"use client";

import { CheckCircle2, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type Settings } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useLive } from "../live-provider";
import { Button, Card, Switch } from "../ui";

const IDLE_PRESETS = [0, 15, 30, 60, 180];

export function SettingsPanel({ settings, onSettings }: { settings: Settings | null; onSettings: (s: Settings) => void }) {
  const { models } = useLive();
  const [draft, setDraft] = useState<Settings | null>(settings);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => setDraft(settings), [settings]);

  if (!draft || !settings) return <Card className="p-8 text-center text-sm text-muted">Loading…</Card>;
  const dirty = JSON.stringify(draft) !== JSON.stringify(settings);
  const set = <K extends keyof Settings>(k: K, v: Settings[K]) => setDraft({ ...draft, [k]: v });

  const save = async () => {
    setError(null);
    try {
      const s = await api<Settings>("/settings", { method: "PUT", json: draft });
      onSettings(s);
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    } catch (e) { setError((e as Error).message); }
  };

  return (
    <div className="space-y-4">
      <Section title="Models" desc="Which model the chat uses and what loads when the PC starts.">
        <Row label="Default model for new chats">
          <Select value={draft.default_model} onChange={(v) => set("default_model", v)}
            options={models.map((m) => ({ value: m.id, label: m.name }))} />
        </Row>
        <Row label="Load on startup" hint="Loaded automatically when the server starts, so it's ready when you are.">
          <Select value={draft.startup_model ?? ""} onChange={(v) => set("startup_model", v || null)}
            options={[{ value: "", label: "Nothing" }, ...models.map((m) => ({ value: m.id, label: m.name }))]} />
        </Row>
        <Row label="Unload when idle" hint="Frees the GPU after this long without a message. The next message loads it again.">
          <div className="flex flex-wrap gap-1">
            {IDLE_PRESETS.map((p) => (
              <button key={p} onClick={() => set("idle_unload_minutes", p)}
                className={cn("rounded-md border px-2.5 py-1 text-xs transition-colors",
                  draft.idle_unload_minutes === p ? "border-accent bg-accent/15 text-foreground" : "border-border-strong bg-surface-2 text-muted hover:text-foreground")}>
                {p === 0 ? "Never" : p < 60 ? `${p} min` : `${p / 60} h`}
              </button>
            ))}
          </div>
        </Row>
      </Section>

      <Section title="Chats" desc="Small conveniences handled by the CPU helper.">
        <Row label="Name chats automatically" hint="The helper writes a short title after the first reply. Chats you've renamed are left alone.">
          <Switch checked={draft.smart_titles} onCheckedChange={(v) => set("smart_titles", v)} />
        </Row>
      </Section>

      <Section title="Privacy" desc="Chats run and stay on your PC. Nothing is sent anywhere else.">
        <Row label="Save conversations" hint="Saved as files in web/data/conversations on the PC, and indexed for search. Incognito chats are never saved. Memory is in its own tab.">
          <Switch checked={draft.save_conversations} onCheckedChange={(v) => set("save_conversations", v)} />
        </Row>
      </Section>

      <Section title="System prompt" desc="Instructions given to the model before every conversation. Leave empty for the built-in default.">
        <textarea
          value={draft.system_prompt}
          onChange={(e) => set("system_prompt", e.target.value)}
          rows={6}
          placeholder="You are a helpful assistant…"
          className="w-full resize-y rounded-lg border border-border-strong bg-surface-2 px-3 py-2 text-sm text-foreground placeholder:text-subtle focus:border-accent focus:outline-none"
        />
      </Section>

      <div className="sticky bottom-0 flex items-center justify-end gap-3 border-t border-border bg-background/80 py-3 backdrop-blur">
        {error && <span className="text-xs text-danger">{error}</span>}
        {dirty && <Button size="sm" variant="ghost" onClick={() => setDraft(settings)}>Discard</Button>}
        <Button size="sm" variant="primary" onClick={save} disabled={!dirty}>
          {saved ? <CheckCircle2 className="h-3.5 w-3.5" /> : <Save className="h-3.5 w-3.5" />} {saved ? "Saved" : "Save changes"}
        </Button>
      </div>
    </div>
  );
}

function Section({ title, desc, children }: { title: string; desc: string; children: React.ReactNode }) {
  return (
    <Card>
      <div className="border-b border-border px-5 py-4">
        <div className="font-medium">{title}</div>
        <div className="mt-0.5 text-[13px] text-muted">{desc}</div>
      </div>
      <div className="space-y-5 px-5 py-4">{children}</div>
    </Card>
  );
}

function Row({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="min-w-0">
        <div className="text-[13px]">{label}</div>
        {hint && <div className="mt-0.5 text-xs text-subtle">{hint}</div>}
      </div>
      {children}
    </div>
  );
}

function Select({ value, onChange, options }: { value: string; onChange: (v: string) => void; options: { value: string; label: string }[] }) {
  return (
    <select value={value} onChange={(e) => onChange(e.target.value)}
      className="h-8 rounded-lg border border-border-strong bg-surface-2 px-2.5 text-[13px] text-foreground focus:border-accent focus:outline-none">
      {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
    </select>
  );
}
