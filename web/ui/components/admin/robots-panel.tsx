"use client";

// The Robots tab: desk robots calling the deskbot endpoint, live. Which robots are online, what
// they're doing right now, each one's conversation (replies stream in as the model writes them),
// and a log of every call, including refused ones from outside the Tailscale network.
import { Bot, Check, Copy, Globe, Mic, ShieldAlert, Sparkles, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api, type DeskbotActivity, type DeskbotEvent, type DeskbotOverview, type DeskbotRecord, type DeskbotRobot } from "@/lib/api";
import { clockTime, cn, timeAgo } from "@/lib/utils";
import { useLive } from "../live-provider";
import { Badge, Button, Card, StatusDot } from "../ui";
import { PersonalityCard } from "./personality-card";

const HOST = "100.97.9.97";
const LOG_MAX = 120;

type Live = { text: string; status?: string } | null;

export function RobotsPanel() {
  const { connected, onDeskbot } = useLive();
  const [info, setInfo] = useState<DeskbotOverview | null>(null);
  const [robots, setRobots] = useState<DeskbotRobot[]>([]);
  const [log, setLog] = useState<DeskbotActivity[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [record, setRecord] = useState<DeskbotRecord | null>(null);
  const [live, setLive] = useState<Record<string, Live>>({});   // replies being written, per robot
  const [follow, setFollow] = useState(true);
  const [, tick] = useState(0);
  const selectedRef = useRef<string | null>(null);
  const followRef = useRef(true);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  selectedRef.current = selected;
  followRef.current = follow;

  const loadOverview = useCallback(async () => {
    try {
      const d = await api<DeskbotOverview>("/deskbot/robots");
      setInfo(d);
      setRobots(d.robots);
      setLog(d.activity.slice().reverse());
      setSelected((s) => s ?? d.robots[0]?.ip ?? null);
    } catch { /* server down: keep what we have */ }
  }, []);
  const loadRecord = useCallback(async (ip: string) => {
    try { setRecord(await api<DeskbotRecord>(`/deskbot/robots/${ip}`)); }
    catch { setRecord(null); }
  }, []);

  useEffect(() => { if (connected) loadOverview(); }, [connected, loadOverview]);
  useEffect(() => { if (selected) { stick.current = true; loadRecord(selected); } else setRecord(null); }, [selected, loadRecord]);
  useEffect(() => { const id = setInterval(() => tick((n) => n + 1), 10_000); return () => clearInterval(id); }, []);

  // live events from the server
  useEffect(() => onDeskbot((e: DeskbotEvent) => {
    const ip = e.robot;
    if (e.event === "token") {
      setLive((l) => ({ ...l, [ip]: { text: (l[ip]?.text ?? "") + e.text } }));
      setRobots((rs) => rs.map((r) => r.ip === ip && r.busy !== "replying" ? { ...r, busy: "replying" } : r));
      return;
    }
    setLog((l) => [e, ...l].slice(0, LOG_MAX));
    if (e.event === "refused") return;
    setRobots((rs) => {
      const now = e.t;
      const has = rs.some((r) => r.ip === ip);
      const base: DeskbotRobot[] = has ? rs : [{ ip, name: e.name ?? null, first_seen: now, last_seen: now, messages: 0, summarised: 0, busy: null, online: true }, ...rs];
      return base.map((r) => {
        if (r.ip !== ip) return r;
        const n = { ...r, last_seen: now, online: true, name: e.name ?? r.name };
        if (e.event === "seen") n.last_call = e.call;
        if (e.event === "ask") { n.busy = "thinking"; n.messages += 1; }
        if (e.event === "reply") { n.busy = null; if (e.text) n.messages += 1; else n.messages = Math.max(0, n.messages - 1); }
        if (e.event === "cleared") { n.messages = 0; n.summarised = 0; }
        return n;
      }).sort((a, b) => (b.last_seen ?? 0) - (a.last_seen ?? 0));
    });
    if (e.event === "ask") {
      setLive((l) => ({ ...l, [ip]: { text: "" } }));
      if (followRef.current && selectedRef.current !== ip) setSelected(ip);   // loads it, question included
      else if (selectedRef.current === ip) {
        setRecord((r) => r ? { ...r, messages: [...r.messages, { role: "user", content: e.text ?? "", t: e.t }] } : r);
      }
      if (!selectedRef.current) setSelected(ip);
    } else if (e.event === "tool") {
      setRobots((rs) => rs.map((r) => r.ip === ip ? { ...r, busy: "searching" } : r));
      setLive((l) => ({ ...l, [ip]: { text: l[ip]?.text ?? "", status: e.text } }));
    } else if (e.event === "status") {
      setLive((l) => ({ ...l, [ip]: { text: l[ip]?.text ?? "", status: e.message } }));
    } else if (e.event === "reply") {
      setLive((l) => ({ ...l, [ip]: null }));
      if (selectedRef.current === ip) loadRecord(ip);   // the saved, cleaned-up version
    } else if (e.event === "cleared" && selectedRef.current === ip) {
      loadRecord(ip);
    }
  }), [onDeskbot, loadRecord]);

  // keep the conversation scrolled to the newest message unless you've scrolled up
  const current = selected ? live[selected] : null;
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [record, current?.text]);

  const now = Date.now() / 1000;
  const isOnline = (r: DeskbotRobot) => !!r.busy || (r.last_seen != null && now - r.last_seen < (info?.online_s ?? 120));
  const online = robots.filter(isOnline).length;
  const robot = robots.find((r) => r.ip === selected) ?? null;

  const clear = async () => {
    if (!selected) return;
    await api(`/deskbot/robots/${selected}`, { method: "DELETE" }).catch(() => {});
    loadRecord(selected);
  };

  return (
    <div className="space-y-4">
      <Endpoint info={info} online={online} total={robots.length} />

      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        {/* ---- robots ---- */}
        <Card className="h-fit overflow-hidden">
          <div className="flex h-11 items-center justify-between border-b border-border px-4">
            <span className="text-[13px] font-medium">Robots</span>
            <label className="flex cursor-pointer items-center gap-1.5 text-[11.5px] text-subtle" title="Switch to whichever robot is talking">
              <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} className="accent-[#3291ff]" />
              Follow live
            </label>
          </div>
          {robots.length === 0 && (
            <div className="px-4 py-8 text-center text-[13px] text-subtle">
              No robot has called yet. They appear here the moment one connects.
            </div>
          )}
          <div className="divide-y divide-border">
            {robots.map((r) => {
              const on = isOnline(r);
              return (
                <button key={r.ip} type="button" onClick={() => setSelected(r.ip)}
                  className={cn("flex w-full items-center gap-3 px-4 py-3 text-left transition-colors hover:bg-surface-2", selected === r.ip && "bg-surface-2")}>
                  <div className={cn("relative flex h-9 w-9 shrink-0 items-center justify-center rounded-full border bg-black",
                    r.busy ? "border-cyan/60 text-cyan shadow-[0_0_14px_rgba(80,227,194,0.35)]" : on ? "border-success/40 text-[#62c073]" : "border-border-strong text-subtle")}>
                    <Bot className="h-4 w-4" />
                    <span className="absolute -bottom-0.5 -right-0.5"><StatusDot tone={r.busy ? "blue" : on ? "green" : "gray"} pulse={!!r.busy} /></span>
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5 truncate text-[13px] font-medium text-foreground">
                      {r.name ?? "Unnamed robot"}
                      {r.personality && <Sparkles className="h-3 w-3 shrink-0 text-[#b9a3ff]" aria-label="Has its own personality" />}
                    </div>
                    <div className="truncate font-mono text-[11px] text-subtle">{r.ip}</div>
                  </div>
                  <div className="shrink-0 text-right text-[11px]">
                    <div className={cn(r.busy ? "text-cyan" : on ? "text-[#62c073]" : "text-subtle")}>
                      {r.busy === "thinking" ? "Thinking…" : r.busy === "searching" ? "Searching…" : r.busy === "replying" ? "Replying…" : on ? "Online" : r.last_seen ? timeAgo(r.last_seen) : "—"}
                    </div>
                    <div className="text-subtle">{r.messages} msgs</div>
                  </div>
                </button>
              );
            })}
          </div>
        </Card>

        {/* ---- the selected robot's conversation ---- */}
        <Card className="flex h-[560px] min-w-0 flex-col overflow-hidden">
          <div className="flex h-11 shrink-0 items-center gap-2 border-b border-border px-4">
            {robot ? (
              <>
                <span className="text-[13px] font-medium">{robot.name ?? "Unnamed robot"}</span>
                <span className="font-mono text-[11px] text-subtle">{robot.ip}</span>
                {robot.busy && <Badge tone="blue">{robot.busy}</Badge>}
                {record?.summary && <Badge tone="violet">{record.summary.covers} older messages summarised</Badge>}
                <div className="ml-auto"><ClearButton onClear={clear} disabled={!record || !!robot.busy} /></div>
              </>
            ) : <span className="text-[13px] text-subtle">Conversation</span>}
          </div>
          <div ref={scrollRef} className="flex-1 space-y-4 overflow-y-auto px-4 py-4"
            onScroll={(e) => { const el = e.currentTarget; stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60; }}>
            {!robot && <Empty text="Pick a robot to watch its conversation." />}
            {robot && !record && !current && <Empty text="No conversation yet. It will appear here as the robot talks." />}
            {record?.summary && (
              <details className="rounded-lg border border-violet/25 bg-violet/5 px-3 py-2 text-[12.5px] text-muted">
                <summary className="cursor-pointer text-[#b9a3ff]">Summary of the {record.summary.covers} oldest messages</summary>
                <p className="mt-2 whitespace-pre-wrap leading-relaxed">{record.summary.text}</p>
              </details>
            )}
            {record?.messages.map((m, i) => <Line key={i} role={m.role} text={m.content} t={m.t} tools={m.tools} />)}
            {current && (
              <Line role="assistant" text={current.text} live status={current.status ?? (current.text ? undefined : "Thinking…")} />
            )}
          </div>
        </Card>
      </div>

      <PersonalityCard robot={robot} robotPersonality={record?.ip === robot?.ip ? record?.personality : undefined}
        onRobotSaved={() => { if (selected) loadRecord(selected); loadOverview(); }} />

      <ConnectionLog log={log} robots={robots} />
    </div>
  );
}

function Endpoint({ info, online, total }: { info: DeskbotOverview | null; online: number; total: number }) {
  const url = `http://${HOST}:${info?.port ?? 8101}/deskbot`;
  const [copied, setCopied] = useState(false);
  return (
    <Card className="flex flex-wrap items-center gap-x-6 gap-y-3 px-4 py-3">
      <div className="min-w-0">
        <div className="text-[11px] uppercase tracking-wider text-subtle">Endpoint</div>
        <button type="button" className="mt-0.5 flex items-center gap-1.5 font-mono text-[13px] text-foreground hover:text-[#7cb7ff]"
          onClick={() => { navigator.clipboard?.writeText(url); setCopied(true); setTimeout(() => setCopied(false), 1200); }}>
          {url} {copied ? <Check className="h-3.5 w-3.5 text-[#62c073]" /> : <Copy className="h-3.5 w-3.5 text-subtle" />}
        </button>
      </div>
      <Stat label="Model" value={info?.model_name ?? "…"} />
      <Stat label="Access" value="Tailscale only" />
      <Stat label="Online" value={`${online} of ${total}`} />
    </Card>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-[11px] uppercase tracking-wider text-subtle">{label}</div>
      <div className="mt-0.5 text-[13px] text-foreground">{value}</div>
    </div>
  );
}

function Line({ role, text, t, live, status, tools }: { role: "user" | "assistant"; text: string; t?: number; live?: boolean; status?: string; tools?: string[] }) {
  const heard = role === "user";
  return (
    <div className={cn("flex gap-3", heard && "flex-row-reverse")}>
      <div className={cn("mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border",
        heard ? "border-border-strong bg-surface-2 text-muted" : "border-accent/40 bg-black text-[#7cb7ff]")}>
        {heard ? <Mic className="h-3.5 w-3.5" /> : <Bot className="h-3.5 w-3.5" />}
      </div>
      <div className={cn("min-w-0 max-w-[80%]", heard && "text-right")}>
        <div className="mb-1 flex items-center gap-2 text-[11px] text-subtle" style={{ justifyContent: heard ? "flex-end" : undefined }}>
          <span>{heard ? "Heard at the desk" : "Robot said"}</span>
          {t ? <span title={new Date(t * 1000).toLocaleString()}>{clockTime(t)}</span> : null}
        </div>
        {tools?.map((x, i) => (
          <div key={i} className="mb-1 flex items-center gap-1.5 text-[12px] text-subtle"><Globe className="h-3 w-3 text-cyan/70" /> {x}</div>
        ))}
        <div className={cn("inline-block whitespace-pre-wrap rounded-2xl px-3.5 py-2 text-left text-[13.5px] leading-relaxed",
          heard ? "bg-surface-3 text-foreground" : "border border-border bg-surface-2 text-foreground", live && "border-cyan/30")}>
          {text}
          {live && <span className="ml-0.5 inline-block h-3.5 w-1.5 translate-y-0.5 animate-pulse bg-cyan/80" />}
          {status && <span className="text-subtle">{text ? " " : ""}{status}</span>}
        </div>
      </div>
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return <div className="flex h-full items-center justify-center text-center text-[13px] text-subtle">{text}</div>;
}

function ClearButton({ onClear, disabled }: { onClear: () => void; disabled?: boolean }) {
  const [armed, setArmed] = useState(false);
  useEffect(() => { if (!armed) return; const id = setTimeout(() => setArmed(false), 3000); return () => clearTimeout(id); }, [armed]);
  return (
    <Button size="sm" variant={armed ? "danger" : "ghost"} disabled={disabled}
      onClick={() => { if (armed) { setArmed(false); onClear(); } else setArmed(true); }}>
      <Trash2 className="h-3.5 w-3.5" /> {armed ? "Click again to clear" : "Clear conversation"}
    </Button>
  );
}

const TONE: Record<string, "neutral" | "blue" | "green" | "amber" | "red" | "violet"> = {
  seen: "neutral", ask: "blue", reply: "green", status: "amber", waiting: "amber", cleared: "violet", refused: "red", tool: "blue",
};

function ConnectionLog({ log, robots }: { log: DeskbotActivity[]; robots: DeskbotRobot[] }) {
  const names = Object.fromEntries(robots.map((r) => [r.ip, r.name]));
  const describe = (e: DeskbotActivity) => {
    switch (e.event) {
      case "seen": return `connected: ${e.call}`;
      case "refused": return `refused (not on Tailscale): ${e.call}`;
      case "ask": return `“${clip(e.text)}”`;
      case "reply": return e.error && !e.text ? `failed: ${e.error}` : `“${clip(e.text)}”${e.seconds != null ? ` · ${e.seconds}s` : ""}`;
      case "status": return e.message ?? e.status ?? "";
      case "waiting": return "waiting for its previous question to finish";
      case "tool": return e.text ?? "";
      case "cleared": return `conversation cleared${e.by === "dashboard" ? " from the dashboard" : " by the robot"}`;
      default: return "";
    }
  };
  return (
    <Card className="overflow-hidden">
      <div className="flex h-11 items-center justify-between border-b border-border px-4">
        <span className="text-[13px] font-medium">Connection log</span>
        <span className="text-[11.5px] text-subtle">Since the server started · newest first</span>
      </div>
      <div className="max-h-72 divide-y divide-border overflow-y-auto">
        {log.length === 0 && <div className="px-4 py-6 text-center text-[13px] text-subtle">No calls yet.</div>}
        {log.map((e, i) => (
          <div key={`${e.t}-${i}`} className="flex items-start gap-3 px-4 py-2 text-[12.5px]">
            <span className="w-20 shrink-0 font-mono text-[11px] text-subtle">{clockTime(e.t)}</span>
            <Badge tone={TONE[e.event] ?? "neutral"} className="w-16 shrink-0 justify-center">
              {e.event === "refused" && <ShieldAlert className="h-3 w-3" />}{e.event === "seen" ? "call" : e.event}
            </Badge>
            <span className="w-40 shrink-0 truncate font-mono text-[11.5px] text-muted" title={e.robot}>{names[e.robot] ?? e.robot}</span>
            <span className={cn("min-w-0 flex-1 break-words", e.event === "refused" ? "text-[#ff8a8e]" : "text-muted")}>{describe(e)}</span>
          </div>
        ))}
      </div>
    </Card>
  );
}

const clip = (s?: string, n = 140) => (!s ? "" : s.length > n ? s.slice(0, n - 1) + "…" : s);
