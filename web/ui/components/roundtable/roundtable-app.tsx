"use client";

import {
  ArrowRight, Bot, Brain, ChevronDown, Gauge, History, MessageSquare, Pencil, Play, Plus, RotateCcw, Search,
  Send, Square, Trash2, Users,
} from "lucide-react";
import { DropdownMenu } from "radix-ui";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, streamEvents, type GenStats, type Persona, type RoundtableEntry, type RoundtableEvent, type RoundtableRecord,
  type RoundtableSummary, type Settings,
} from "@/lib/api";
import { cn } from "@/lib/utils";
import { StatusPill, type Phase } from "../chat/chat-app";
import { CopyButton, Markdown } from "../chat/markdown";
import { ModelPicker } from "../chat/model-picker";
import { useLive } from "../live-provider";
import { Logo } from "../sidebar";
import { Button, Tooltip } from "../ui";
import { PersonaEditor } from "./persona-editor";
import { DEFAULT_SEATS, MAX_SEATS, iconFor, turnBody } from "./personas";
import { PERSONA_MIME, TableViz, type TablePhase, type TableVizHandle } from "./table-viz";

type Status = "idle" | "running" | "done" | "stopped" | "error";
type Entry = RoundtableEntry & { live?: boolean };
const TURN_CHOICES = [4, 6, 8, 12, 16];

export function RoundtableApp() {
  const { state, models, connected, refreshModels, system } = useLive();
  const [library, setLibrary] = useState<Persona[]>([]);
  const [seats, setSeats] = useState<Persona[]>([]);
  const [task, setTask] = useState("");
  const [say, setSay] = useState("");
  const [turns, setTurns] = useState(8);
  const [selected, setSelected] = useState<string | null>(null);
  const [reasoning, setReasoning] = useState<string | null>(null);
  const [entries, setEntries] = useState<Entry[]>([]);
  const [final, setFinal] = useState<{ speaker: string; text: string } | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [phase, setPhase] = useState<Phase>(null);
  const [speaking, setSpeaking] = useState<string | null>(null);
  const [ticker, setTicker] = useState<string | null>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [liveTps, setLiveTps] = useState<number | null>(null);
  const [pending, setPending] = useState<string[]>([]);
  const [editing, setEditing] = useState<Persona | null>(null);
  const [query, setQuery] = useState("");
  const [history, setHistory] = useState<RoundtableSummary[]>([]);
  const [turnNo, setTurnNo] = useState(0);
  const [seatDrag, setSeatDrag] = useState(false);
  const [libWidth, setLibWidth] = usePanelWidth("roundtable.library", 284, 220, 460);
  const [logWidth, setLogWidth] = usePanelWidth("roundtable.transcript", 440, 320, 900);
  const runId = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const vizRef = useRef<TableVizHandle>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const restored = useRef(false);
  const running = status === "running";
  const model = models.find((m) => m.id === selected) ?? null;
  const names = useMemo(() => Object.fromEntries(models.map((m) => [m.id, m.name])), [models]);
  const byId = useMemo(() => {
    const m = new Map<string, Persona>();
    for (const p of [...library, ...seats]) m.set(p.id, p);
    return m;
  }, [library, seats]);

  // ---- load ----
  const refreshLibrary = useCallback(async () => {
    const list = await api<Persona[]>("/personas").catch(() => null);
    if (!list) return;
    setLibrary(list);
    if (!restored.current) {
      restored.current = true;
      let ids = DEFAULT_SEATS;
      try { ids = JSON.parse(localStorage.getItem("rt-seats") ?? "null") ?? DEFAULT_SEATS; } catch { /* keep defaults */ }
      setSeats(ids.map((id) => list.find((p) => p.id === id)).filter(Boolean).slice(0, MAX_SEATS) as Persona[]);
      setTask(localStorage.getItem("rt-task") ?? "");
      const t = Number(localStorage.getItem("rt-turns"));
      if (TURN_CHOICES.includes(t)) setTurns(t);
    }
  }, []);
  const refreshHistory = useCallback(() => { api<RoundtableSummary[]>("/roundtables").then(setHistory).catch(() => {}); }, []);
  useEffect(() => {
    refreshLibrary();
    refreshHistory();
    api<Settings>("/settings").then((s) => setSelected((cur) => cur ?? s.default_model)).catch(() => {});
    return () => abortRef.current?.abort();
  }, [refreshLibrary, refreshHistory]);
  useEffect(() => { if (!selected && state?.model) setSelected(state.model); }, [state?.model, selected]);
  useEffect(() => { if (restored.current) localStorage.setItem("rt-seats", JSON.stringify(seats.map((s) => s.id))); }, [seats]);
  useEffect(() => { if (restored.current) localStorage.setItem("rt-task", task); }, [task]);
  useEffect(() => { localStorage.setItem("rt-turns", String(turns)); }, [turns]);

  // keep the transcript pinned to the bottom while it grows, unless you've scrolled up
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [entries, final]);

  const selectModel = async (id: string) => {
    setSelected(id);
    setBanner(null);
    api("/settings", { method: "PUT", json: { default_model: id } }).catch(() => {});
    if (state?.model === id && (state.status === "ready" || state.status === "loading")) return;
    try { await api(`/models/${id}/load`, { method: "POST", json: {} }); refreshModels(); }
    catch (e) { setBanner((e as Error).message); }
  };

  // ---- seating ----
  const seat = (id: string, index?: number) => {
    const p = byId.get(id);
    if (!p || running) return;
    setSeats((cur) => {
      const rest = cur.filter((s) => s.id !== id);
      if (rest.length >= MAX_SEATS) return cur;
      const i = Math.max(0, Math.min(rest.length, index ?? rest.length));
      return [...rest.slice(0, i), p, ...rest.slice(i)];
    });
  };
  const unseat = (id: string) => { if (!running) setSeats((cur) => cur.filter((s) => s.id !== id)); };

  // ---- personas ----
  const savePersona = async (p: Persona) => {
    const saved = await api<Persona>("/personas", { method: "POST", json: { ...p, id: p.id || null } });
    await refreshLibrary();
    setSeats((cur) => cur.map((s) => (s.id === p.id ? saved : s)));
    setEditing(null);
  };
  const deletePersona = async (p: Persona) => {
    await api(`/personas/${p.id}`, { method: "DELETE" }).catch(() => {});
    setSeats((cur) => cur.filter((s) => s.id !== p.id));
    await refreshLibrary();
    setEditing(null);
  };

  // ---- running ----
  const patchLast = (fn: (e: Entry & { kind: "turn" }) => Entry) =>
    setEntries((cur) => {
      for (let i = cur.length - 1; i >= 0; i--) {
        const e = cur[i];
        if (e.kind === "turn") return [...cur.slice(0, i), fn(e), ...cur.slice(i + 1)];
      }
      return cur;
    });

  const start = async () => {
    const text = task.trim();
    if (!text || seats.length < 2 || running || !selected) return;
    setEntries([]); setFinal(null); setBanner(null); setPending([]); setTurnNo(0); setStatus("running");
    setTicker("Handing the task to the table…");
    stickRef.current = true;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let speaker: string | null = null, first = 0, count = 0;
    try {
      for await (const ev of streamEvents<RoundtableEvent>("/api/roundtable", {
        task: text, seats, model: selected, max_turns: turns, reasoning: reasoning ?? undefined,
      }, ctrl.signal)) {
        switch (ev.type) {
          case "start":
            runId.current = ev.run_id;
            vizRef.current?.send("user", "core");
            break;
          case "status":
            if (ev.status === "loading" || ev.status === "queued") { setPhase(ev.status); setTicker(ev.message ?? null); }
            break;
          case "turn": {
            speaker = ev.speaker;
            first = 0; count = 0;
            const p = byId.get(ev.speaker);
            setSpeaking(ev.speaker);
            setTurnNo(ev.index + 1);
            setPhase("generating");
            if (ev.index === 0) vizRef.current?.send("core", ev.speaker);
            setTicker(`${p?.name ?? "Someone"} is ${ev.last ? "writing the final answer" : "speaking"}`);
            setEntries((cur) => [...cur, { kind: "turn", speaker: ev.speaker, content: "", from: ev.from, task: ev.task, live: true }]);
            break;
          }
          case "content":
          case "reasoning": {
            if (!first) first = performance.now();
            count++;
            if (count % 8 === 0) setLiveTps(Math.round((count / ((performance.now() - first) / 1000)) * 10) / 10 || null);
            if (speaker) vizRef.current?.pulse(speaker, ev.type);
            setPhase(ev.type === "reasoning" ? "thinking" : "generating");
            const k = ev.type, t = ev.text;
            patchLast((e) => (k === "content" ? { ...e, content: e.content + t } : { ...e, reasoning: (e.reasoning ?? "") + t }));
            break;
          }
          case "done":
            patchLast((e) => ({ ...e, stats: ev.stats, live: false }));
            setLiveTps(null);
            break;
          case "handoff": {
            const a = byId.get(ev.from), b = byId.get(ev.to);
            patchLast((e) => ({ ...e, to: ev.to, handoff: ev.task }));
            vizRef.current?.send(ev.from, ev.to);
            setSpeaking(null);
            setTicker(`${a?.name} → ${b?.name}${ev.task ? `: ${ev.task}` : ""}`);
            break;
          }
          case "user":
            setPending((cur) => cur.slice(1));
            setEntries((cur) => [...cur, { kind: "user", text: ev.text }]);
            vizRef.current?.send("user", "core");
            break;
          case "final":
            setFinal({ speaker: ev.speaker, text: ev.text });
            patchLast((e) => ({ ...e, final: true }));
            vizRef.current?.finale(ev.speaker);
            break;
          case "error":
            setBanner(ev.message);
            break;
          case "end":
            setStatus(ev.reason === "final" || ev.reason === "turns" ? "done" : ev.reason === "error" ? "error" : "stopped");
            setTicker(ev.reason === "final" ? "The table reached an answer" : ev.reason === "turns" ? "Out of turns"
              : ev.reason === "stopped" ? "Stopped" : null);
            break;
        }
      }
    } catch (e) {
      if (!ctrl.signal.aborted) { setBanner((e as Error).message); setStatus("error"); }
    } finally {
      setStatus((s) => (s === "running" ? "stopped" : s));
      setSpeaking(null); setPhase(null); setLiveTps(null); setPending([]);
      setEntries((cur) => cur.map((e) => (e.kind === "turn" && e.live ? { ...e, live: false } : e)));
      runId.current = null;
      abortRef.current = null;
      refreshHistory();
    }
  };

  const stop = async () => {
    setTicker("Stopping…");
    if (runId.current) await api(`/roundtable/${runId.current}/stop`, { method: "POST" }).catch(() => abortRef.current?.abort());
    else abortRef.current?.abort();
  };

  const interject = async () => {
    const text = say.trim();
    if (!text || !runId.current) return;
    setSay("");
    setPending((cur) => [...cur, text]);
    await api(`/roundtable/${runId.current}/say`, { method: "POST", json: { text } }).catch((e) => setBanner((e as Error).message));
  };

  const openRecord = async (id: string) => {
    if (running) return;
    const r = await api<RoundtableRecord>(`/roundtables/${id}`).catch(() => null);
    if (!r) return;
    setSeats(r.seats);
    setTask(r.task);
    setEntries(r.log);
    setFinal(r.final);
    setStatus(r.reason === "error" ? "error" : r.final ? "done" : "stopped");
    setTicker(null);
    stickRef.current = false;
    setTimeout(() => scrollRef.current?.scrollTo({ top: 0 }), 0);
  };
  const deleteRecord = async (id: string) => {
    await api(`/roundtables/${id}`, { method: "DELETE" }).catch(() => {});
    refreshHistory();
  };
  const reset = () => { setEntries([]); setFinal(null); setStatus("idle"); setTicker(null); setBanner(null); };

  // ---- what the table shows ----
  const vizPhase: TablePhase = !connected ? "offline"
    : running && phase !== "loading" && phase !== "queued" ? "running"
    : phase === "loading" || state?.status === "loading" || state?.status === "unloading" ? "loading"
    : state?.status === "ready" ? "idle" : "offline";
  const seatedIds = new Set(seats.map((s) => s.id));
  const q = query.trim().toLowerCase();
  const shown = library.filter((p) => !q || `${p.name} ${p.role} ${p.prompt}`.toLowerCase().includes(q));
  const mine = shown.filter((p) => !p.builtin), presets = shown.filter((p) => p.builtin);
  const canStart = connected && !!selected && seats.length >= 2 && task.trim().length > 0;
  const finalBy = final ? byId.get(final.speaker) : null;

  return (
    <div className="flex h-full">
      {/* ---- persona library ---- */}
      <aside
        className={cn("relative flex h-full shrink-0 flex-col border-r border-border bg-surface transition-colors", seatDrag && "bg-danger/5")}
        style={{ width: libWidth }}
        onDragOver={(e) => { if (e.dataTransfer.types.includes("application/x-seat")) { e.preventDefault(); setSeatDrag(true); } }}
        onDragLeave={() => setSeatDrag(false)}
        onDrop={(e) => { const id = e.dataTransfer.getData("application/x-seat"); setSeatDrag(false); if (id) unseat(id); }}
      >
        <div className="flex h-14 items-center px-4"><Link href="/"><Logo /></Link></div>
        <div className="flex items-center justify-between px-4 pb-2">
          <div>
            <div className="text-[13px] font-medium text-foreground">Personas</div>
            <div className="text-[11.5px] text-subtle">Drag onto the table · up to {MAX_SEATS}</div>
          </div>
          <Tooltip label="Create a persona">
            <Button size="icon" variant="secondary" onClick={() => setEditing({ id: "", name: "", role: "", icon: "UserRound", color: "#3291ff", prompt: "" })}>
              <Plus className="h-4 w-4" />
            </Button>
          </Tooltip>
        </div>
        <div className="relative px-3">
          <Search className="pointer-events-none absolute left-5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-subtle" />
          <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Find a persona"
            className="h-8 w-full rounded-lg border border-transparent bg-transparent pl-8 pr-2 text-[13px] text-foreground placeholder:text-subtle focus:border-border-strong focus:bg-surface-2 focus:outline-none" />
        </div>
        <div className="mt-2 flex-1 space-y-4 overflow-y-auto px-2 pb-4">
          {mine.length > 0 && <Group label="Yours" list={mine} seated={seatedIds} running={running} full={seats.length >= MAX_SEATS} onAdd={seat} onEdit={setEditing} />}
          <Group label="Presets" list={presets} seated={seatedIds} running={running} full={seats.length >= MAX_SEATS} onAdd={seat} onEdit={setEditing} />
        </div>
        {seatDrag && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center border-2 border-dashed border-danger/40 text-[13px] text-[#ff8a8e]">
            Drop to take them off the table
          </div>
        )}
        <ResizeHandle side="right" width={libWidth} onResize={setLibWidth} label="Resize the persona panel" />
      </aside>

      <main className="relative flex min-w-0 flex-1 flex-col bg-background">
        <header className="relative z-20 flex h-14 shrink-0 items-center gap-2 border-b border-border px-3">
          <div className="flex items-center gap-1.5 px-1.5 text-sm font-medium"><Users className="h-4 w-4 text-subtle" /> Roundtable</div>
          <span className="text-border-strong">/</span>
          <ModelPicker models={models} selected={selected} state={state} onSelect={selectModel} />
          <StatusPill names={names} phase={running ? phase : null} liveTps={liveTps} />
          <div className="ml-auto flex items-center gap-1">
            <HistoryMenu items={history} onOpen={openRecord} onDelete={deleteRecord} disabled={running} />
            <Tooltip label="Agent: the model runs code in a sandbox">
              <Link href="/agent" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground">
                <Bot className="h-4 w-4" /> <span className="hidden md:inline">Agent</span>
              </Link>
            </Tooltip>
            <Tooltip label="Back to chat">
              <Link href="/" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground">
                <MessageSquare className="h-4 w-4" /> <span className="hidden md:inline">Chat</span>
              </Link>
            </Tooltip>
            <Tooltip label="Admin: models, system and settings">
              <Link href="/admin" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground">
                <Gauge className="h-4 w-4" /> <span className="hidden md:inline">Admin</span>
              </Link>
            </Tooltip>
          </div>
        </header>

        <div className="flex min-h-0 flex-1">
          {/* ---- the table ---- */}
          <section className="relative flex min-w-0 flex-1 flex-col">
            <div className="dot-grid pointer-events-none absolute inset-0 [mask-image:radial-gradient(ellipse_at_center,black_25%,transparent_70%)]" />
            <div className="pointer-events-none absolute inset-x-16 top-16 bottom-56 rounded-full bg-gradient-to-r from-cyan/10 via-accent/10 to-violet/15 blur-3xl" />
            <TableViz
              ref={vizRef}
              seats={seats}
              speaking={speaking}
              phase={vizPhase}
              editable={!running}
              onDropPersona={seat}
              onRemove={unseat}
              onEdit={setEditing}
              className="min-h-0 flex-1"
            />
            <div className="pointer-events-none relative flex items-end justify-between gap-4 px-5 pb-2 font-mono text-[10.5px] uppercase tracking-wider text-subtle">
              <div className="flex min-w-0 items-center gap-2">
                <span className={cn("h-1.5 w-1.5 shrink-0 rounded-full",
                  running ? "bg-cyan" : vizPhase === "loading" ? "bg-warning" : vizPhase === "idle" ? "bg-success" : "bg-subtle")} />
                <span className="truncate normal-case tracking-normal text-[12px] text-muted">
                  {ticker ?? (seats.length < 2 ? "Seat at least two personas" : vizPhase === "offline" ? "No model loaded" : "Ready when you are")}
                </span>
              </div>
              <div className="shrink-0">
                {seats.length} personas{running || turnNo ? ` · turn ${turnNo}/${turns}` : ""}{liveTps ? ` · ${liveTps} tok/s` : ""} · GPU {system?.gpu?.util ?? 0}%
              </div>
            </div>

            {/* ---- task and controls ---- */}
            <div className="relative px-4 pb-4">
              {banner && <div className="mx-auto mb-2 max-w-3xl rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[13px] text-[#ff8a8e]">{banner}</div>}
              <div className="mx-auto max-w-3xl rounded-2xl border border-border-strong bg-surface-2/90 p-2 shadow-[0_0_0_1px_rgba(255,255,255,0.02)] backdrop-blur focus-within:border-[#3a3a3a]">
                {running ? (
                  <textarea
                    value={say}
                    onChange={(e) => setSay(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); interject(); } }}
                    rows={2}
                    placeholder="Join in: your message reaches the table after the current turn…"
                    className="block w-full resize-none bg-transparent px-2 py-1.5 text-[14.5px] leading-relaxed text-foreground placeholder:text-subtle focus:outline-none"
                  />
                ) : (
                  <textarea
                    value={task}
                    onChange={(e) => setTask(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (canStart) start(); } }}
                    rows={2}
                    placeholder="Give the table a task: a question to debate, a plan to make, something to design…"
                    className="block w-full resize-none bg-transparent px-2 py-1.5 text-[14.5px] leading-relaxed text-foreground placeholder:text-subtle focus:outline-none"
                  />
                )}
                <div className="flex items-center gap-2 px-1">
                  <Segment label="Turns" options={TURN_CHOICES.map((n) => ({ value: String(n), label: String(n) }))} value={String(turns)}
                    onChange={(v) => setTurns(Number(v))} disabled={running} />
                  {model && model.reasoning.length > 1 && (
                    <Segment label={<Brain className="h-3.5 w-3.5" />} disabled={running}
                      options={model.reasoning.slice(0, 3).map((r) => ({ value: r, label: r[0].toUpperCase() + r.slice(1) }))}
                      value={reasoning && model.reasoning.includes(reasoning) ? reasoning : model.default_reasoning}
                      onChange={setReasoning} />
                  )}
                  <div className="ml-auto flex items-center gap-2">
                    {!running && entries.length > 0 && (
                      <Button size="sm" variant="ghost" onClick={reset}><RotateCcw className="h-3.5 w-3.5" /> Clear</Button>
                    )}
                    {running ? (
                      <>
                        <Button size="sm" variant="secondary" onClick={interject} disabled={!say.trim()}><Send className="h-3.5 w-3.5" /> Send</Button>
                        <Button size="sm" variant="danger" onClick={stop}><Square className="h-3 w-3 fill-current" /> Stop</Button>
                      </>
                    ) : (
                      <Button size="sm" variant="primary" onClick={start} disabled={!canStart}>
                        <Play className="h-3.5 w-3.5 fill-current" /> {entries.length ? "Run again" : "Start roundtable"}
                      </Button>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* ---- transcript ---- */}
          <section className="relative flex shrink-0 flex-col border-l border-border bg-surface/60" style={{ width: logWidth }}>
            <ResizeHandle side="left" width={logWidth} onResize={setLogWidth} label="Resize the transcript" />
            <div className="flex h-11 shrink-0 items-center justify-between border-b border-border px-4">
              <span className="text-[13px] font-medium">Transcript</span>
              <span className="font-mono text-[11px] text-subtle">{entries.filter((e) => e.kind === "turn").length} turns</span>
            </div>
            <div ref={scrollRef} className="flex-1 space-y-5 overflow-y-auto px-4 py-4"
              onScroll={(e) => { const el = e.currentTarget; stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80; }}>
              {entries.length === 0 && !final && (
                <div className="flex h-full flex-col items-center justify-center px-6 text-center">
                  <Users className="h-6 w-6 text-subtle" />
                  <p className="mt-3 text-[13px] text-muted">The discussion will appear here.</p>
                  <p className="mt-1 text-[12px] leading-relaxed text-subtle">
                    The persona at the top of the table speaks first. Each one hands the work to whoever should go next,
                    and the table finishes with one final answer.
                  </p>
                </div>
              )}
              {entries.map((e, i) => e.kind === "user"
                ? <UserLine key={i} text={e.text} />
                : <Turn key={i} entry={e} who={byId.get(e.speaker)} to={e.to ? byId.get(e.to) : undefined} />)}
              {pending.map((t, i) => <UserLine key={`p${i}`} text={t} pending />)}
              {final && (
                <div className="relative rounded-xl p-px" style={{ background: "linear-gradient(120deg,#50e3c2,#3291ff 45%,#8b5cf6)" }}>
                  <div className="rounded-[11px] bg-surface p-4">
                    <div className="mb-2 flex items-center gap-2">
                      <span className="text-gradient text-[13px] font-semibold">Final answer</span>
                      {finalBy && <span className="text-[11.5px] text-subtle">written by {finalBy.name}</span>}
                      <span className="ml-auto"><CopyButton text={final.text} /></span>
                    </div>
                    <div className="prose-chat text-[14px]"><Markdown text={final.text} /></div>
                  </div>
                </div>
              )}
              {status === "stopped" && !final && entries.length > 0 && <div className="text-center text-[12px] text-subtle">Stopped before an answer.</div>}
            </div>
          </section>
        </div>
      </main>

      <PersonaEditor persona={editing} onClose={() => setEditing(null)} onSave={savePersona} onDelete={deletePersona} />
    </div>
  );
}

function Group({ label, list, seated, running, full, onAdd, onEdit }: {
  label: string; list: Persona[]; seated: Set<string>; running: boolean; full: boolean;
  onAdd: (id: string) => void; onEdit: (p: Persona) => void;
}) {
  if (!list.length) return null;
  return (
    <div>
      <div className="px-2 pb-1 text-[11px] font-medium text-subtle">{label}</div>
      <div className="space-y-1">
        {list.map((p) => {
          const Icon = iconFor(p);
          const on = seated.has(p.id);
          return (
            <div
              key={p.id}
              draggable={!running && !on}
              onDragStart={(e) => { e.dataTransfer.setData(PERSONA_MIME, p.id); e.dataTransfer.effectAllowed = "copyMove"; }}
              className={cn("group flex items-start gap-2.5 rounded-lg border border-transparent px-2 py-2 transition-colors",
                on ? "opacity-45" : "cursor-grab hover:border-border hover:bg-surface-2 active:cursor-grabbing")}
            >
              <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border bg-black"
                style={{ borderColor: p.color + "99", color: p.color, boxShadow: `0 0 10px ${p.color}33` }}>
                <Icon className="h-3.5 w-3.5" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-1.5">
                  <span className="truncate text-[13px] font-medium text-foreground">{p.name}</span>
                  {on && <span className="font-mono text-[9.5px] uppercase tracking-wider text-subtle">seated</span>}
                </div>
                <div className="truncate text-[11.5px] text-subtle">{p.role}</div>
              </div>
              <div className="hidden shrink-0 items-center gap-0.5 group-hover:flex">
                <button onClick={() => onEdit(p)} className="rounded p-1 text-subtle hover:text-foreground" aria-label={`Edit ${p.name}`}>
                  <Pencil className="h-3.5 w-3.5" />
                </button>
                {!on && !running && !full && (
                  <button onClick={() => onAdd(p.id)} className="rounded p-1 text-subtle hover:text-foreground" aria-label={`Seat ${p.name}`}>
                    <Plus className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Turn({ entry, who, to }: { entry: Entry & { kind: "turn" }; who?: Persona; to?: Persona }) {
  const Icon = who ? iconFor(who) : Users;
  const color = who?.color ?? "#a1a1a1";
  const { body, final } = turnBody(entry.content);
  const writing = entry.live && final !== null;
  const ToIcon = to ? iconFor(to) : null;
  return (
    <div className="flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border bg-black"
        style={{ borderColor: color + "99", color, boxShadow: entry.live ? `0 0 14px ${color}88` : undefined }}>
        <Icon className="h-3.5 w-3.5" />
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline gap-2">
          <span className="text-[13px] font-medium" style={{ color }}>{who?.name ?? entry.speaker_name ?? "Persona"}</span>
          <span className="truncate text-[11px] text-subtle">{who?.role}</span>
        </div>
        {entry.reasoning && (
          <details className="mt-1 text-[12px] text-subtle">
            <summary className="cursor-pointer select-none hover:text-muted">Thought it through</summary>
            <div className="mt-1 whitespace-pre-wrap border-l border-border-strong pl-3 leading-relaxed">{entry.reasoning}</div>
          </details>
        )}
        {body ? (
          <div className="prose-chat mt-1 text-[14px] [&_p]:leading-relaxed"><Markdown text={body} /></div>
        ) : entry.live && !writing ? (
          <div className="mt-1 text-[13px] text-subtle"><span className="shimmer-text">{entry.reasoning ? "Thinking…" : "Gathering thoughts…"}</span></div>
        ) : entry.final || writing ? null : (
          <div className="mt-1 text-[13px] text-subtle">(said nothing)</div>
        )}
        {writing && (
          <div className="mt-2 rounded-lg border border-border bg-surface-2 p-3">
            <div className="mb-1 text-[11.5px]"><span className="shimmer-text">Writing the final answer…</span></div>
            <div className="prose-chat text-[14px]"><Markdown text={final || " "} /></div>
          </div>
        )}
        {to && ToIcon && (
          <div className="mt-2 inline-flex max-w-full items-start gap-1.5 rounded-lg border border-border bg-surface-2 px-2 py-1 text-[12px] text-muted">
            <ArrowRight className="mt-0.5 h-3 w-3 shrink-0" style={{ color: to.color }} />
            <ToIcon className="mt-0.5 h-3 w-3 shrink-0" style={{ color: to.color }} />
            <span><span className="font-medium" style={{ color: to.color }}>{to.name}</span>{entry.handoff ? `: ${entry.handoff}` : ""}</span>
          </div>
        )}
        {entry.final && <div className="mt-1 text-[12px] text-subtle">Wrote the final answer ↓</div>}
        {entry.stats && <StatsLine stats={entry.stats} />}
      </div>
    </div>
  );
}

function StatsLine({ stats }: { stats: GenStats }) {
  return (
    <div className="mt-1.5 font-mono text-[10.5px] text-subtle">
      {stats.completion_tokens} tokens{stats.tokens_per_second ? ` · ${stats.tokens_per_second} tok/s` : ""} · {stats.seconds.toFixed(1)}s
    </div>
  );
}

function UserLine({ text, pending }: { text: string; pending?: boolean }) {
  return (
    <div className="flex justify-end">
      <div className={cn("max-w-[85%] rounded-2xl bg-surface-3 px-3.5 py-2 text-[13.5px] leading-relaxed text-foreground", pending && "opacity-60")}>
        <div className="mb-0.5 text-[11px] text-subtle">{pending ? "You · waiting for this turn to end" : "You joined in"}</div>
        <div className="whitespace-pre-wrap">{text}</div>
      </div>
    </div>
  );
}

export function Segment({ label, options, value, onChange, disabled }: {
  label: React.ReactNode; options: { value: string; label: string }[]; value: string; onChange: (v: string) => void; disabled?: boolean;
}) {
  return (
    <div className={cn("flex items-center gap-1.5 text-[12px] text-subtle", disabled && "opacity-50")}>
      <span className="flex items-center">{label}</span>
      <div className="flex rounded-lg border border-border bg-black/40 p-0.5">
        {options.map((o) => (
          <button key={o.value} disabled={disabled} onClick={() => onChange(o.value)}
            className={cn("rounded-md px-2 py-0.5 text-[12px] transition-colors",
              o.value === value ? "bg-surface-3 text-foreground" : "text-subtle hover:text-foreground")}>
            {o.label}
          </button>
        ))}
      </div>
    </div>
  );
}

function HistoryMenu({ items, onOpen, onDelete, disabled }: {
  items: RoundtableSummary[]; onOpen: (id: string) => void; onDelete: (id: string) => void; disabled: boolean;
}) {
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild disabled={disabled}>
        <button className="group inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground disabled:opacity-40 data-[state=open]:bg-surface-3">
          <History className="h-4 w-4" /> <span className="hidden md:inline">History</span>
          <ChevronDown className="h-3 w-3 transition-transform group-data-[state=open]:rotate-180" />
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content align="end" sideOffset={6} className="z-50 max-h-[420px] w-[340px] overflow-y-auto rounded-xl border border-border-strong bg-surface-2 p-1.5 shadow-2xl">
          {items.length === 0 && <div className="px-3 py-6 text-center text-[12.5px] text-subtle">Finished roundtables are saved here (unless saving chats is off in Admin).</div>}
          {items.map((r) => (
            <DropdownMenu.Item key={r.id} onSelect={() => onOpen(r.id)}
              className="group flex cursor-pointer items-start gap-2 rounded-lg px-2.5 py-2 outline-none data-[highlighted]:bg-surface-3">
              <div className="min-w-0 flex-1">
                <div className="truncate text-[13px] text-foreground">{r.title}</div>
                <div className="mt-1 flex items-center gap-1.5">
                  <div className="flex -space-x-1">
                    {r.seats.map((s, i) => {
                      const I = iconFor(s);
                      return (
                        <span key={i} className="flex h-4 w-4 items-center justify-center rounded-full border bg-black" style={{ borderColor: s.color, color: s.color }}>
                          <I className="h-2.5 w-2.5" />
                        </span>
                      );
                    })}
                  </div>
                  <span className="font-mono text-[10.5px] text-subtle">
                    {r.turns} turns · {r.finished ? "answered" : "unfinished"} · {new Date(r.updated * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short" })}
                  </span>
                </div>
              </div>
              <button onClick={(e) => { e.stopPropagation(); e.preventDefault(); onDelete(r.id); }}
                className="hidden rounded p-1 text-subtle hover:text-[#ff8a8e] group-data-[highlighted]:block" aria-label="Delete">
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </DropdownMenu.Item>
          ))}
          {items.length > 0 && <div className="px-2.5 pb-1 pt-2 text-[11px] text-subtle">Opening one shows its transcript.</div>}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

// A side panel's width, remembered in this browser. Returns [width, set(width | null)]; null resets it.
function usePanelWidth(key: string, initial: number, min: number, max: number) {
  const clamp = useCallback((n: number) => Math.round(Math.min(max, Math.max(min, n))), [min, max]);
  const [width, setWidth] = useState(() => {
    const saved = Number(typeof window === "undefined" ? NaN : window.localStorage.getItem(key));
    return Number.isFinite(saved) && saved > 0 ? clamp(saved) : initial;
  });
  const set = useCallback((n: number | null) => {
    const next = n === null ? initial : clamp(n);
    setWidth(next);
    try { window.localStorage.setItem(key, String(next)); } catch { /* private mode */ }
  }, [key, initial, clamp]);
  return [width, set] as const;
}

// A thin grip on a panel's inner edge: drag to resize, double-click to reset.
function ResizeHandle({ side, width, onResize, label }: {
  side: "left" | "right"; width: number; onResize: (n: number | null) => void; label: string;
}) {
  const start = useRef<{ x: number; w: number } | null>(null);
  const [active, setActive] = useState(false);
  const dir = side === "right" ? 1 : -1;
  return (
    <div
      role="separator"
      aria-orientation="vertical"
      aria-label={label}
      aria-valuenow={width}
      tabIndex={0}
      title="Drag to resize · double-click to reset"
      className={cn("group absolute inset-y-0 z-30 w-2 cursor-col-resize touch-none outline-none", side === "right" ? "-right-1" : "-left-1")}
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        start.current = { x: e.clientX, w: width };
        e.currentTarget.setPointerCapture(e.pointerId);
        setActive(true);
        document.body.style.cursor = "col-resize";
        document.body.style.userSelect = "none";
      }}
      onPointerMove={(e) => { if (start.current) onResize(start.current.w + (e.clientX - start.current.x) * dir); }}
      onPointerUp={() => { start.current = null; setActive(false); document.body.style.cursor = ""; document.body.style.userSelect = ""; }}
      onPointerCancel={() => { start.current = null; setActive(false); document.body.style.cursor = ""; document.body.style.userSelect = ""; }}
      onDoubleClick={() => onResize(null)}
      onKeyDown={(e) => {
        if (e.key === "ArrowLeft") { e.preventDefault(); onResize(width - 16 * dir); }
        if (e.key === "ArrowRight") { e.preventDefault(); onResize(width + 16 * dir); }
      }}
    >
      <div className={cn("mx-auto h-full w-px transition-colors group-hover:bg-accent/60 group-focus-visible:bg-accent",
        active ? "bg-accent" : "bg-transparent")} />
    </div>
  );
}
