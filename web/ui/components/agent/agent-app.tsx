"use client";

import {
  Bot, Brain, Check, ChevronDown, CloudSun, Code2, FileText, Globe, Search, FolderTree, Gauge, History, Lock, MessageSquare, PenLine,
  Play, RefreshCw, RotateCcw, Shield, ShieldCheck, Square, Terminal, Trash2, Users, X,
} from "lucide-react";
import { Dialog, DropdownMenu } from "radix-ui";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api, streamEvents, type AgentCall, type AgentEvent, type AgentInfo, type AgentRecord, type AgentRunSummary,
  type AgentStep, type Settings, type ToolResult, type WorkspaceFile,
} from "@/lib/api";
import { cn } from "@/lib/utils";
import { StatusPill, type Phase } from "../chat/chat-app";
import { CopyButton, Markdown } from "../chat/markdown";
import { ModelPicker } from "../chat/model-picker";
import { useLive } from "../live-provider";
import { NeuralViz, type NeuralVizHandle, type VizPhase } from "../neural-viz";
import { Logo } from "../sidebar";
import { Button, Switch, Tooltip } from "../ui";
import { Segment } from "../roundtable/roundtable-app";

type Status = "idle" | "running" | "done" | "stopped" | "error";
type CallState = "approval" | "queued" | "running" | "done";
type LiveCall = AgentCall & { state: CallState };
type Step = Omit<AgentStep, "calls"> & { calls: LiveCall[]; live?: boolean };
const STEP_CHOICES = [5, 10, 20];

const TOOL_LOOK: Record<string, { label: string; icon: typeof Terminal }> = {
  run_python: { label: "Run Python", icon: Code2 },
  run_shell: { label: "Run a command", icon: Terminal },
  list_files: { label: "List files", icon: FolderTree },
  read_file: { label: "Read a file", icon: FileText },
  write_file: { label: "Write a file", icon: PenLine },
  web_search: { label: "Search the web", icon: Search },
  read_webpage: { label: "Read a web page", icon: Globe },
  weather: { label: "Weather", icon: CloudSun },
};
const WEB_ARG: Record<string, string> = { web_search: "query", read_webpage: "url", weather: "place" };

/** What the model wrote, without its tool calls (including one still being written). */
function prose(text: string) {
  const open = text.indexOf("<tool_call>");
  const before = open === -1 ? text : text.slice(0, open);
  return { text: before.replace(/<\/?tool_call>/g, "").trim(), calling: open !== -1 };
}

export function AgentApp() {
  const { state, models, connected, refreshModels, system } = useLive();
  const [selected, setSelected] = useState<string | null>(null);
  const [info, setInfo] = useState<AgentInfo | null>(null);
  const [task, setTask] = useState("");
  const [shownTask, setShownTask] = useState("");
  const [maxSteps, setMaxSteps] = useState(10);
  const [auto, setAuto] = useState(false);
  const [reasoning, setReasoning] = useState<string | null>(null);
  const [steps, setSteps] = useState<Step[]>([]);
  const [answer, setAnswer] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>("idle");
  const [phase, setPhase] = useState<Phase>(null);
  const [banner, setBanner] = useState<string | null>(null);
  const [liveTps, setLiveTps] = useState<number | null>(null);
  const [files, setFiles] = useState<WorkspaceFile[]>([]);
  const [viewing, setViewing] = useState<{ path: string; text: string; truncated: boolean } | null>(null);
  const [history, setHistory] = useState<AgentRunSummary[]>([]);
  const [runMode, setRunMode] = useState<AgentInfo["mode"] | null>(null);
  const runId = useRef<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const vizRef = useRef<NeuralVizHandle>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const running = status === "running";
  const model = models.find((m) => m.id === selected) ?? null;
  const names = useMemo(() => Object.fromEntries(models.map((m) => [m.id, m.name])), [models]);

  const refreshFiles = useCallback(() => { api<WorkspaceFile[]>("/agent/files").then(setFiles).catch(() => {}); }, []);
  const refreshHistory = useCallback(() => { api<AgentRunSummary[]>("/agent/runs").then(setHistory).catch(() => {}); }, []);
  useEffect(() => {
    refreshFiles();
    refreshHistory();
    api<Settings>("/settings").then((s) => setSelected((cur) => cur ?? s.default_model)).catch(() => {});
    setTask(localStorage.getItem("agent-task") ?? "");
    const n = Number(localStorage.getItem("agent-steps"));
    if (STEP_CHOICES.includes(n)) setMaxSteps(n);
    return () => abortRef.current?.abort();
  }, [refreshFiles, refreshHistory]);
  useEffect(() => { if (!selected && state?.model) setSelected(state.model); }, [state?.model, selected]);
  useEffect(() => { if (selected) api<AgentInfo>(`/agent/info?model=${selected}`).then(setInfo).catch(() => setInfo(null)); }, [selected]);
  useEffect(() => { localStorage.setItem("agent-task", task); }, [task]);
  useEffect(() => { localStorage.setItem("agent-steps", String(maxSteps)); }, [maxSteps]);
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [steps, answer]);

  const selectModel = async (id: string) => {
    setSelected(id);
    setBanner(null);
    api("/settings", { method: "PUT", json: { default_model: id } }).catch(() => {});
    if (state?.model === id && (state.status === "ready" || state.status === "loading")) return;
    try { await api(`/models/${id}/load`, { method: "POST", json: {} }); refreshModels(); }
    catch (e) { setBanner((e as Error).message); }
  };

  const patchStep = (fn: (s: Step) => Step) => setSteps((cur) => (cur.length ? [...cur.slice(0, -1), fn(cur[cur.length - 1])] : cur));
  const patchCall = (id: string, fn: (c: LiveCall) => LiveCall) =>
    setSteps((cur) => cur.map((s) => (s.calls.some((c) => c.id === id) ? { ...s, calls: s.calls.map((c) => (c.id === id ? fn(c) : c)) } : s)));

  const start = async () => {
    const text = task.trim();
    if (!text || running || !selected) return;
    setSteps([]); setAnswer(null); setBanner(null); setStatus("running"); setShownTask(text);
    stickRef.current = true;
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let first = 0, count = 0;
    try {
      for await (const ev of streamEvents<AgentEvent>("/api/agent", {
        task: text, model: selected, max_steps: maxSteps, auto_approve: auto, reasoning: reasoning ?? undefined,
      }, ctrl.signal)) {
        switch (ev.type) {
          case "start": runId.current = ev.run_id; setRunMode(ev.mode); break;
          case "status": if (ev.status === "loading" || ev.status === "queued") setPhase(ev.status); break;
          case "step":
            first = 0; count = 0;
            setPhase("generating");
            setSteps((cur) => [...cur, { kind: "step", content: "", reasoning: "", calls: [], live: true }]);
            break;
          case "content":
          case "reasoning": {
            if (!first) first = performance.now();
            if (++count % 8 === 0) setLiveTps(Math.round((count / ((performance.now() - first) / 1000)) * 10) / 10 || null);
            setPhase(ev.type === "reasoning" ? "thinking" : "generating");
            const k = ev.type, t = ev.text;
            patchStep((s) => (k === "content" ? { ...s, content: s.content + t } : { ...s, reasoning: (s.reasoning ?? "") + t }));
            break;
          }
          case "done": patchStep((s) => ({ ...s, stats: ev.stats, live: false })); setLiveTps(null); setPhase(null); break;
          case "tool_call":
            patchStep((s) => ({ ...s, calls: [...s.calls, { id: ev.call_id, name: ev.name, arguments: ev.arguments, state: ev.needs_approval ? "approval" : "queued" }] }));
            break;
          case "tool_running": patchCall(ev.call_id, (c) => ({ ...c, state: "running" })); break;
          case "tool_result": {
            const { type: _t, call_id, ...result } = ev;
            patchCall(call_id, (c) => ({ ...c, state: "done", result: result as ToolResult }));
            refreshFiles();
            break;
          }
          case "answer": setAnswer(ev.text); patchStep((s) => ({ ...s, answer: true })); break;
          case "error": setBanner(ev.message); break;
          case "end":
            setStatus(ev.reason === "answered" ? "done" : ev.reason === "error" ? "error" : ev.reason === "steps" ? "done" : "stopped");
            if (ev.reason === "steps") setBanner(`Used all ${maxSteps} steps without a final answer.`);
            break;
        }
      }
    } catch (e) {
      if (!ctrl.signal.aborted) { setBanner((e as Error).message); setStatus("error"); }
    } finally {
      setStatus((s) => (s === "running" ? "stopped" : s));
      setPhase(null); setLiveTps(null);
      setSteps((cur) => cur.map((s) => ({ ...s, live: false, calls: s.calls.map((c) => (c.state === "done" ? c : { ...c, state: "done" as const, result: c.result ?? { exit_code: null, output: "Not run.", seconds: 0, denied: true } })) })));
      runId.current = null; abortRef.current = null;
      refreshFiles(); refreshHistory();
    }
  };

  const decide = async (callId: string, allow: boolean) => {
    if (!runId.current) return;
    patchCall(callId, (c) => ({ ...c, state: allow ? "queued" : "done", result: allow ? undefined : { exit_code: null, output: "You declined to run this.", seconds: 0, denied: true } }));
    await api(`/agent/${runId.current}/approve`, { method: "POST", json: { call_id: callId, allow } }).catch((e) => setBanner((e as Error).message));
  };
  const setAutoLive = async (v: boolean) => {
    setAuto(v);
    if (runId.current) await api(`/agent/${runId.current}/auto`, { method: "POST", json: { auto_approve: v } }).catch(() => {});
  };
  const stop = async () => {
    if (runId.current) await api(`/agent/${runId.current}/stop`, { method: "POST" }).catch(() => abortRef.current?.abort());
    else abortRef.current?.abort();
  };
  const reset = () => { setSteps([]); setAnswer(null); setStatus("idle"); setBanner(null); setShownTask(""); };

  const openRecord = async (id: string) => {
    if (running) return;
    const r = await api<AgentRecord>(`/agent/runs/${id}`).catch(() => null);
    if (!r) return;
    setShownTask(r.task); setTask(r.task); setAnswer(r.answer); setRunMode(r.mode);
    setSteps(r.log.map((s) => ({ ...s, calls: s.calls.map((c) => ({ ...c, state: "done" as const })) })));
    setStatus(r.answer !== null ? "done" : "stopped");
    setBanner(null);
    stickRef.current = false;
    setTimeout(() => scrollRef.current?.scrollTo({ top: 0 }), 0);
  };
  const deleteRecord = async (id: string) => { await api(`/agent/runs/${id}`, { method: "DELETE" }).catch(() => {}); refreshHistory(); };
  const openFile = async (path: string) => {
    const f = await api<{ path: string; text: string; truncated: boolean }>(`/agent/file?path=${encodeURIComponent(path)}`).catch(() => null);
    if (f) setViewing(f);
  };
  const deleteFile = async (path: string) => { await api(`/agent/file?path=${encodeURIComponent(path)}`, { method: "DELETE" }).catch(() => {}); refreshFiles(); };

  const empty = steps.length === 0 && !shownTask;
  const vizPhase: VizPhase = !connected ? "offline"
    : phase === "loading" || state?.status === "loading" || state?.status === "unloading" ? "loading"
    : state?.status === "error" ? "error" : state?.status === "ready" ? "idle" : "offline";
  const canStart = connected && !!selected && task.trim().length > 0;
  const mode = running || steps.length ? runMode ?? info?.mode : info?.mode;

  const composer = (
    <div className="rounded-2xl border border-border-strong bg-surface-2/90 p-2 backdrop-blur focus-within:border-[#3a3a3a]">
      <textarea
        value={task}
        onChange={(e) => setTask(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (canStart && !running) start(); } }}
        rows={2}
        disabled={running}
        placeholder={model ? `Give ${model.name} a task: analyse some numbers, write and test a script, work something out…` : "Choose a model to start"}
        className="block w-full resize-none bg-transparent px-2 py-1.5 text-[14.5px] leading-relaxed text-foreground placeholder:text-subtle focus:outline-none disabled:opacity-50"
      />
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 px-1">
        <Segment label="Steps" options={STEP_CHOICES.map((n) => ({ value: String(n), label: String(n) }))} value={String(maxSteps)}
          onChange={(v) => setMaxSteps(Number(v))} disabled={running} />
        {model && model.reasoning.length > 1 && (
          <Segment label={<Brain className="h-3.5 w-3.5" />} disabled={running}
            options={model.reasoning.slice(0, 3).map((r) => ({ value: r, label: r[0].toUpperCase() + r.slice(1) }))}
            value={reasoning && model.reasoning.includes(reasoning) ? reasoning : model.default_reasoning}
            onChange={setReasoning} />
        )}
        <Tooltip label="Run code and write files without asking first (still inside the sandbox)">
          <label className="flex cursor-pointer items-center gap-2 text-[12px] text-subtle">
            <Switch checked={auto} onCheckedChange={setAutoLive} /> Auto-approve
          </label>
        </Tooltip>
        <div className="ml-auto flex items-center gap-2">
          {!running && steps.length > 0 && <Button size="sm" variant="ghost" onClick={reset}><RotateCcw className="h-3.5 w-3.5" /> New task</Button>}
          {running ? (
            <Button size="sm" variant="danger" onClick={stop}><Square className="h-3 w-3 fill-current" /> Stop</Button>
          ) : (
            <Button size="sm" variant="primary" onClick={start} disabled={!canStart}><Play className="h-3.5 w-3.5 fill-current" /> {steps.length ? "Run again" : "Start"}</Button>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex h-full flex-col">
      <header className="relative z-20 flex h-14 shrink-0 items-center gap-2 border-b border-border px-3">
        <Link href="/" className="mr-1 hidden sm:block"><Logo /></Link>
        <span className="hidden text-border-strong sm:inline">/</span>
        <div className="flex items-center gap-1.5 px-1.5 text-sm font-medium"><Bot className="h-4 w-4 text-subtle" /> Agent</div>
        <span className="text-border-strong">/</span>
        <ModelPicker models={models} selected={selected} state={state} onSelect={selectModel} />
        <StatusPill names={names} phase={running ? phase : null} liveTps={liveTps} />
        <div className="ml-auto flex items-center gap-1">
          <HistoryMenu items={history} onOpen={openRecord} onDelete={deleteRecord} disabled={running} />
          <NavLink href="/roundtable" icon={Users} label="Roundtable" />
          <NavLink href="/" icon={MessageSquare} label="Chat" />
          <NavLink href="/admin" icon={Gauge} label="Admin" />
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <main className="relative flex min-w-0 flex-1 flex-col">
          {empty ? (
            <div className="relative flex flex-1 flex-col items-center justify-center overflow-y-auto px-4 pb-10">
              <div className="dot-grid pointer-events-none absolute inset-0 [mask-image:radial-gradient(ellipse_at_center,black_20%,transparent_70%)]" />
              <div className="relative w-full max-w-4xl">
                <div className="relative mx-auto h-[300px] w-full">
                  <div className="pointer-events-none absolute inset-x-10 inset-y-8 rounded-full bg-gradient-to-r from-cyan/10 via-accent/10 to-violet/15 blur-3xl" />
                  <NeuralViz ref={vizRef} phase={vizPhase} layers={model?.viz.layers} experts={model?.viz.experts ?? 0}
                    activity={(system?.gpu?.util ?? 0) / 100} className="relative h-full w-full" />
                </div>
                <div className="mx-auto mt-4 max-w-3xl">
                  {banner && <Banner text={banner} />}
                  {composer}
                </div>
              </div>
            </div>
          ) : (
            <>
              <div ref={scrollRef} className="flex-1 overflow-y-auto"
                onScroll={(e) => { const el = e.currentTarget; stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80; }}>
                <div className="mx-auto w-full max-w-3xl space-y-6 px-4 pt-8 pb-10">
                  <div className="flex justify-end">
                    <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl bg-surface-3 px-4 py-2.5 text-[15px] leading-relaxed">{shownTask}</div>
                  </div>
                  {steps.map((s, i) => <StepView key={i} step={s} index={i} onDecide={decide} onAlways={() => setAutoLive(true)} />)}
                  {answer !== null && (
                    <div className="rounded-xl p-px" style={{ background: "linear-gradient(120deg,#50e3c2,#3291ff 45%,#8b5cf6)" }}>
                      <div className="rounded-[11px] bg-surface p-4">
                        <div className="mb-2 flex items-center gap-2">
                          <span className="text-gradient text-[13px] font-semibold">Answer</span>
                          <span className="ml-auto"><CopyButton text={answer} /></span>
                        </div>
                        <div className="prose-chat"><Markdown text={answer} /></div>
                      </div>
                    </div>
                  )}
                  {status === "stopped" && answer === null && <div className="text-center text-[12px] text-subtle">Stopped before an answer.</div>}
                </div>
              </div>
              <div className="shrink-0 px-4 pb-4">
                <div className="mx-auto max-w-3xl">
                  {banner && <Banner text={banner} />}
                  {composer}
                </div>
              </div>
            </>
          )}
        </main>

        <SandboxPanel info={info} mode={mode ?? null} modelName={model?.name} files={files} onRefresh={refreshFiles} onOpen={openFile} onDelete={deleteFile} />
      </div>

      <Dialog.Root open={viewing !== null} onOpenChange={(o) => !o && setViewing(null)}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-40 bg-black/70 backdrop-blur-sm" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-50 flex max-h-[80vh] w-[min(820px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 flex-col rounded-2xl border border-border-strong bg-surface shadow-2xl focus:outline-none">
            <div className="flex items-center gap-2 border-b border-border px-4 py-3">
              <FileText className="h-4 w-4 text-subtle" />
              <Dialog.Title className="truncate font-mono text-[13px]">/work/{viewing?.path}</Dialog.Title>
              <Dialog.Description className="sr-only">File contents</Dialog.Description>
              <span className="ml-auto">{viewing && <CopyButton text={viewing.text} />}</span>
              <Dialog.Close className="rounded-md p-1 text-subtle hover:bg-surface-3 hover:text-foreground" aria-label="Close"><X className="h-4 w-4" /></Dialog.Close>
            </div>
            <pre className="flex-1 overflow-auto p-4 font-mono text-[12.5px] leading-relaxed text-[#d4d4d4]">{viewing?.text}{viewing?.truncated ? "\n…(the rest isn't shown)" : ""}</pre>
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  );
}

function NavLink({ href, icon: Icon, label }: { href: string; icon: typeof Terminal; label: string }) {
  return (
    <Link href={href} className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground">
      <Icon className="h-4 w-4" /> <span className="hidden lg:inline">{label}</span>
    </Link>
  );
}

function Banner({ text }: { text: string }) {
  return <div className="mb-2 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[13px] text-[#ff8a8e]">{text}</div>;
}

function StepView({ step, index, onDecide, onAlways }: { step: Step; index: number; onDecide: (id: string, allow: boolean) => void; onAlways: () => void }) {
  const { text, calling } = prose(step.content);
  const preparing = step.live && calling && step.calls.length === 0;
  if (step.answer && !step.reasoning) return null;   // the answer card shows it
  return (
    <div className="flex gap-3">
      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-border-strong bg-surface-2 font-mono text-[11px] text-subtle">{index + 1}</div>
      <div className="min-w-0 flex-1 space-y-2.5">
        {step.reasoning && (
          <details className="text-[12.5px] text-subtle">
            <summary className="cursor-pointer select-none hover:text-muted">{step.live && !step.content ? <span className="shimmer-text">Thinking…</span> : "Thought it through"}</summary>
            <div className="mt-1 whitespace-pre-wrap border-l border-border-strong pl-3 leading-relaxed">{step.reasoning}</div>
          </details>
        )}
        {!step.answer && text && <div className="prose-chat text-[14.5px]"><Markdown text={text} /></div>}
        {step.live && !text && !step.reasoning && <div className="text-[13px]"><span className="shimmer-text">Working out the next step…</span></div>}
        {preparing && <div className="text-[13px]"><span className="shimmer-text">Writing a tool call…</span></div>}
        {step.calls.map((c) => <ToolCard key={c.id} call={c} onDecide={onDecide} onAlways={onAlways} />)}
        {step.stats && !step.live && (
          <div className="font-mono text-[10.5px] text-subtle">{step.stats.completion_tokens} tokens{step.stats.tokens_per_second ? ` · ${step.stats.tokens_per_second} tok/s` : ""} · {step.stats.seconds.toFixed(1)}s</div>
        )}
      </div>
    </div>
  );
}

function ToolCard({ call, onDecide, onAlways }: { call: LiveCall; onDecide: (id: string, allow: boolean) => void; onAlways: () => void }) {
  const look = TOOL_LOOK[call.name] ?? { label: call.name || "Unknown tool", icon: Terminal };
  const Icon = look.icon;
  const a = call.arguments as Record<string, string>;
  const r = call.result;
  const failed = r && !r.denied && (r.timed_out || (r.exit_code !== 0 && r.exit_code !== null) || r.exit_code === null);
  const badge = call.state === "approval" ? { t: "Waiting for you", c: "border-warning/30 bg-warning/10 text-[#ffc961]" }
    : call.state === "queued" ? { t: "Starting", c: "border-border-strong bg-surface-2 text-muted" }
    : call.state === "running" ? { t: "Running", c: "border-accent/30 bg-accent/10 text-[#7cb7ff]" }
    : r?.denied ? { t: "Declined", c: "border-border-strong bg-surface-2 text-subtle" }
    : r?.timed_out ? { t: "Timed out", c: "border-danger/30 bg-danger/10 text-[#ff8a8e]" }
    : failed ? { t: r?.exit_code === null ? "Couldn't run" : `Exit ${r?.exit_code}`, c: "border-danger/30 bg-danger/10 text-[#ff8a8e]" }
    : { t: "Done", c: "border-success/30 bg-success/10 text-[#62c073]" };
  const code = call.name === "run_python" ? "```python\n" + (a.code ?? "") + "\n```"
    : call.name === "run_shell" ? "```bash\n" + (a.command ?? "") + "\n```"
    : call.name === "write_file" ? "```\n" + (a.content ?? "") + "\n```" : null;
  return (
    <div className={cn("overflow-hidden rounded-xl border bg-surface", call.state === "approval" ? "border-warning/40" : "border-border")}>
      <div className="flex items-center gap-2 border-b border-border bg-surface-2/60 px-3 py-2">
        <Icon className="h-3.5 w-3.5 text-muted" />
        <span className="text-[12.5px] font-medium">{look.label}</span>
        {(call.name === "read_file" || call.name === "write_file" || call.name === "list_files") && (
          <span className="truncate font-mono text-[11.5px] text-subtle">{a.path || "/work"}</span>
        )}
        {WEB_ARG[call.name] && <span className="truncate text-[12px] text-muted">{String(a[WEB_ARG[call.name]] ?? "")}</span>}
        <span className={cn("ml-auto rounded-full border px-2 py-0.5 text-[10.5px] font-medium", badge.c)}>{badge.t}</span>
        {r && !r.denied && <span className="font-mono text-[10.5px] text-subtle">{r.seconds}s</span>}
      </div>
      {code && <div className="max-h-80 overflow-auto text-[13px] [&_pre]:!rounded-none [&_pre]:!border-0"><Markdown text={code} /></div>}
      {call.state === "approval" && (
        <div className="flex flex-wrap items-center gap-2 border-t border-border bg-warning/5 px-3 py-2">
          <Shield className="h-3.5 w-3.5 text-[#ffc961]" />
          <span className="text-[12.5px] text-muted">Run this in the sandbox?</span>
          <div className="ml-auto flex gap-2">
            <Button size="sm" variant="ghost" onClick={onAlways}>Allow all for this task</Button>
            <Button size="sm" variant="secondary" onClick={() => onDecide(call.id, false)}><X className="h-3.5 w-3.5" /> Decline</Button>
            <Button size="sm" variant="primary" onClick={() => onDecide(call.id, true)}><Check className="h-3.5 w-3.5" /> Run it</Button>
          </div>
        </div>
      )}
      {r && !r.denied && (
        <details open={(r.output?.length ?? 0) < 1500} className="border-t border-border">
          <summary className="cursor-pointer select-none px-3 py-1.5 font-mono text-[10.5px] uppercase tracking-wider text-subtle hover:text-muted">Output{r.truncated ? " (cut)" : ""}</summary>
          <pre className={cn("max-h-72 overflow-auto whitespace-pre-wrap px-3 pb-3 font-mono text-[12px] leading-relaxed", failed ? "text-[#ff9ea1]" : "text-[#cfcfcf]")}>{r.output || "(no output)"}</pre>
        </details>
      )}
    </div>
  );
}

function SandboxPanel({ info, mode, modelName, files, onRefresh, onOpen, onDelete }: {
  info: AgentInfo | null; mode: AgentInfo["mode"] | null; modelName?: string; files: WorkspaceFile[];
  onRefresh: () => void; onOpen: (p: string) => void; onDelete: (p: string) => void;
}) {
  const ro = mode === "read-only";
  return (
    <aside className="hidden w-[330px] shrink-0 flex-col overflow-y-auto border-l border-border bg-surface/60 lg:flex">
      <div className="border-b border-border p-4">
        <div className="text-[13px] font-medium">Sandbox</div>
        {mode && (
          <div className={cn("mt-3 rounded-xl border p-3", ro ? "border-violet/30 bg-violet/5" : "border-accent/30 bg-accent/5")}>
            <div className="flex items-center gap-2 text-[13px] font-medium">
              {ro ? <Lock className="h-4 w-4 text-[#b9a3ff]" /> : <ShieldCheck className="h-4 w-4 text-[#7cb7ff]" />}
              {ro ? "Read-only" : "Workspace access"}
            </div>
            <p className="mt-1.5 text-[12px] leading-relaxed text-muted">
              {ro
                ? `${modelName ?? "This model"} is abliterated, so it can't change any file on your PC. It can read the workspace, and writes only to a scratch folder in RAM that's wiped when the task ends.`
                : `${modelName ?? "This model"} can create and change files in the agent workspace, and nowhere else.`}
            </p>
          </div>
        )}
        <ul className="mt-3 space-y-1.5 text-[12px] text-subtle">
          <li className="flex gap-2"><span className="text-success">✓</span> Enforced by the Linux kernel (bubblewrap), not by asking the model</li>
          <li className="flex gap-2"><span className="text-success">✓</span> Code has no internet, and no way to reach the dashboard</li>
          {info?.tools.some((t) => t.name in WEB_ARG) && (
            <li className="flex gap-2"><span className="text-cyan">◆</span> Web tools run on the server, public internet only: the model gets text back, never a connection</li>
          )}
          <li className="flex gap-2"><span className="text-success">✓</span> Can't see your home folder, chats or Windows drives</li>
          {info && <li className="flex gap-2"><span className="text-success">✓</span> {info.limits.timeout_s}s per run · {info.limits.memory_gb} GB memory · {info.limits.file_mb} MB per file</li>}
        </ul>
        {info && (
          <div className="mt-4">
            <div className="mb-1.5 text-[11px] font-medium text-subtle">Tools</div>
            <div className="flex flex-wrap gap-1">
              {info.tools.map((t) => {
                const look = TOOL_LOOK[t.name];
                const I = look?.icon ?? Terminal;
                return (
                  <span key={t.name} className="inline-flex items-center gap-1 rounded-md border border-border bg-surface-2 px-1.5 py-0.5 text-[11px] text-muted">
                    <I className="h-3 w-3" /> {look?.label ?? t.name}{t.needs_approval && <span className="text-subtle">· asks</span>}
                  </span>
                );
              })}
            </div>
          </div>
        )}
      </div>
      <div className="flex-1 p-4">
        <div className="flex items-center justify-between">
          <div>
            <div className="text-[13px] font-medium">Workspace</div>
            <div className="font-mono text-[10.5px] text-subtle">/work · web/data/agent/workspace</div>
          </div>
          <Tooltip label="Refresh"><button onClick={onRefresh} className="rounded-md p-1.5 text-subtle hover:bg-surface-3 hover:text-foreground"><RefreshCw className="h-3.5 w-3.5" /></button></Tooltip>
        </div>
        <div className="mt-2 space-y-0.5">
          {files.length === 0 && <div className="py-6 text-center text-[12px] text-subtle">Empty. Files a non-abliterated model creates appear here.</div>}
          {files.map((f) => (
            <div key={f.path} className="group flex items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-surface-2">
              <FileText className="h-3.5 w-3.5 shrink-0 text-subtle" />
              <button onClick={() => onOpen(f.path)} className="min-w-0 flex-1 truncate text-left font-mono text-[12px] text-muted hover:text-foreground">{f.path}</button>
              <span className="font-mono text-[10.5px] text-subtle">{f.size < 1024 ? `${f.size} B` : `${(f.size / 1024).toFixed(1)} KB`}</span>
              <button onClick={() => onDelete(f.path)} className="hidden rounded p-0.5 text-subtle hover:text-[#ff8a8e] group-hover:block" aria-label={`Delete ${f.path}`}><Trash2 className="h-3.5 w-3.5" /></button>
            </div>
          ))}
        </div>
      </div>
    </aside>
  );
}

function HistoryMenu({ items, onOpen, onDelete, disabled }: { items: AgentRunSummary[]; onOpen: (id: string) => void; onDelete: (id: string) => void; disabled: boolean }) {
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild disabled={disabled}>
        <button className="group inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground disabled:opacity-40 data-[state=open]:bg-surface-3">
          <History className="h-4 w-4" /> <span className="hidden lg:inline">History</span>
          <ChevronDown className="h-3 w-3 transition-transform group-data-[state=open]:rotate-180" />
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content align="end" sideOffset={6} className="z-50 max-h-[420px] w-[340px] overflow-y-auto rounded-xl border border-border-strong bg-surface-2 p-1.5 shadow-2xl">
          {items.length === 0 && <div className="px-3 py-6 text-center text-[12.5px] text-subtle">Past tasks are saved here (unless saving chats is off in Admin).</div>}
          {items.map((r) => (
            <DropdownMenu.Item key={r.id} onSelect={() => onOpen(r.id)} className="group flex cursor-pointer items-start gap-2 rounded-lg px-2.5 py-2 outline-none data-[highlighted]:bg-surface-3">
              <div className="min-w-0 flex-1">
                <div className="truncate text-[13px] text-foreground">{r.title}</div>
                <div className="mt-0.5 font-mono text-[10.5px] text-subtle">
                  {r.steps} steps · {r.calls} tool calls · {r.mode === "read-only" ? "read-only" : "workspace"} · {r.answered ? "answered" : "unfinished"}
                </div>
              </div>
              <button onClick={(e) => { e.stopPropagation(); e.preventDefault(); onDelete(r.id); }} className="hidden rounded p-1 text-subtle hover:text-[#ff8a8e] group-data-[highlighted]:block" aria-label="Delete">
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </DropdownMenu.Item>
          ))}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}
