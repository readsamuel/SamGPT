"use client";

import { Bot, EyeOff, Gauge, PanelLeftOpen, Users } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, streamChat, type ConversationSummary, type Conversation, type Message, type Settings } from "@/lib/api";
import { cn, fmtDuration } from "@/lib/utils";
import { useLive } from "../live-provider";
import { NeuralViz, type NeuralVizHandle, type VizPhase } from "../neural-viz";
import { Logo, Sidebar } from "../sidebar";
import { StatusDot, Tooltip, describeState } from "../ui";
import { Composer } from "./composer";
import { ContextMeter, type MeterState } from "./context-meter";
import { MessageView } from "./message";
import { ModelPicker } from "./model-picker";

export type Phase = "loading" | "queued" | "thinking" | "generating" | null;

// crypto.randomUUID() only exists on https/localhost pages; the dashboard is plain http over Tailscale
function newId() {
  const a = new Uint8Array(16);
  crypto.getRandomValues(a);
  return Array.from(a, (b) => b.toString(16).padStart(2, "0")).join("");
}

function useNow(active: boolean) {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(Date.now() / 1000), 500);
    return () => clearInterval(id);
  }, [active]);
  return now;
}

export function ChatApp() {
  const { state, system, models, connected, refreshModels, chatsVersion, summaryEvent } = useLive();
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [convoId, setConvoId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [phase, setPhase] = useState<Phase>(null);
  const [statusText, setStatusText] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [reasoningByModel, setReasoningByModel] = useState<Record<string, string>>({});
  const [incognito, setIncognito] = useState(false);
  const [webOn, setWebOn] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [banner, setBanner] = useState<string | null>(null);
  const [thinkSecs, setThinkSecs] = useState<Record<number, number>>({});
  const [liveTps, setLiveTps] = useState<number | null>(null);
  const [ctx, setCtx] = useState<MeterState | null>(null);
  // incognito chats aren't saved, so this id is how the server finds their (RAM-only) summary
  const sessionRef = useRef<string>("");
  const abortRef = useRef<AbortController | null>(null);
  const vizRef = useRef<NeuralVizHandle>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const streaming = phase !== null;

  const names = useMemo(() => Object.fromEntries(models.map((m) => [m.id, m.name])), [models]);
  const model = models.find((m) => m.id === selected) ?? null;
  const reasoning = (selected && reasoningByModel[selected]) || model?.default_reasoning || "off";

  // ---- initial load: settings, chat list, ?c= in the URL, saved preferences ----
  const refreshConversations = useCallback(async () => {
    try { setConversations(await api<ConversationSummary[]>("/conversations")); } catch { /* offline */ }
  }, []);

  const openConversation = useCallback(async (id: string) => {
    abortRef.current?.abort();
    try {
      const c = await api<Conversation>(`/conversations/${id}`);
      setConvoId(c.id);
      setMessages(c.messages);
      setThinkSecs({});
      setIncognito(false);
      setCtx(c.context ? { ...c.context, live: 0, summarized: c.summary?.covers ?? c.context.summarized ?? 0, summarizing: false } : null);
      window.history.replaceState(null, "", `/?c=${c.id}`);
    } catch {
      setBanner("That chat couldn't be opened. It may have been deleted.");
      window.history.replaceState(null, "", "/");
    }
  }, []);

  useEffect(() => { if (chatsVersion) refreshConversations(); }, [chatsVersion, refreshConversations]);

  useEffect(() => {
    refreshConversations();
    try {
      setReasoningByModel(JSON.parse(localStorage.getItem("reasoning") ?? "{}"));
      setWebOn(localStorage.getItem("web") === "1");
      setSidebarOpen(localStorage.getItem("sidebar") !== "closed");
    } catch { /* ignore */ }
    const c = new URLSearchParams(window.location.search).get("c");
    if (c) openConversation(c);
    api<Settings>("/settings").then((s) => setSelected((cur) => cur ?? s.default_model)).catch(() => {});
  }, [refreshConversations, openConversation]);

  // a summary for this chat started or finished in the background
  useEffect(() => {
    if (!summaryEvent) return;
    const key = incognito ? `s:${sessionRef.current}` : convoId;
    if (summaryEvent.key !== key) return;
    setCtx((c) => {
      if (!c) return c;
      if (summaryEvent.status === "running") return { ...c, summarizing: true };
      if (summaryEvent.status === "done") {
        return { ...c, summarizing: false, summarized: summaryEvent.covers ?? c.summarized, dropped: 0,
          ...(summaryEvent.estimate ? { prompt_tokens: summaryEvent.estimate, completion_tokens: 0, live: 0, estimated: true } : {}) };
      }
      return { ...c, summarizing: false };
    });
  }, [summaryEvent, incognito, convoId]);

  // follow the loaded model when nothing has been picked yet
  useEffect(() => {
    if (!selected && state?.model) setSelected(state.model);
  }, [state?.model, selected]);

  const newChat = useCallback(() => {
    abortRef.current?.abort();
    setConvoId(null);
    setMessages([]);
    setThinkSecs({});
    setCtx(null);
    sessionRef.current = newId();
    setInput("");
    setBanner(null);
    window.history.replaceState(null, "", "/");
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === "o") {
        e.preventDefault();
        newChat();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [newChat]);

  // ---- keep the view pinned to the bottom while a reply streams in ----
  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickRef.current) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const selectModel = async (id: string) => {
    setSelected(id);
    setBanner(null);
    api("/settings", { method: "PUT", json: { default_model: id } }).catch(() => {});
    if (state?.model === id && (state.status === "ready" || state.status === "loading")) return;
    try {
      await api(`/models/${id}/load`, { method: "POST", json: {} });
      refreshModels();
    } catch (e) {
      setBanner((e as Error).message);
    }
  };

  const setReasoning = (lvl: string) => {
    if (!selected) return;
    const next = { ...reasoningByModel, [selected]: lvl };
    setReasoningByModel(next);
    localStorage.setItem("reasoning", JSON.stringify(next));
  };

  // ---- sending ----
  const send = async (text: string, base?: Message[]) => {
    const content = text.trim();
    if (!content || streaming || !selected) return;
    const history: Message[] = [...(base ?? messages), { role: "user", content }];
    const idx = history.length;
    setMessages([...history, { role: "assistant", content: "", reasoning: "", model: selected }]);
    setInput("");
    setBanner(null);
    setLiveTps(null);
    stickRef.current = true;
    setPhase("queued");
    setStatusText("Starting…");
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let thinkStart: number | null = null;
    let firstContent: number | null = null;
    let pieces = 0;

    const update = (fn: (m: Message) => Message) =>
      setMessages((ms) => ms.map((m, i) => (i === idx ? fn(m) : m)));

    try {
      for await (const ev of streamChat({
        messages: history, model: selected, conversation_id: incognito ? null : convoId, reasoning, incognito,
        web: !!model?.web && webOn,
        session_id: incognito ? (sessionRef.current ||= newId()) : null,
      }, ctrl.signal)) {
        switch (ev.type) {
          case "start":
            if (ev.memories?.length) update((m) => ({ ...m, memories: ev.memories!.map((x) => x.text) }));
            if (ev.conversation_id && ev.conversation_id !== convoId) {
              setConvoId(ev.conversation_id);
              window.history.replaceState(null, "", `/?c=${ev.conversation_id}`);
              refreshConversations();
            }
            break;
          case "status":
            if (ev.status === "loading") { setPhase("loading"); setStatusText(ev.message ?? "Loading the model…"); }
            else if (ev.status === "queued") { setPhase("queued"); setStatusText(ev.message ?? "Waiting…"); }
            else { setPhase(reasoning !== "off" ? "thinking" : "generating"); setStatusText(reasoning !== "off" ? "Thinking…" : "Writing…"); }
            break;
          case "context":
            setCtx({ ...ev, live: 0, estimated: false });
            break;
          case "tool_call":
            setPhase("queued");
            setStatusText(`${ev.label}…`);
            update((m) => ({ ...m, tools: [...(m.tools ?? []), { name: ev.name, label: ev.label, arguments: ev.arguments }] }));
            break;
          case "tool_result":
            setStatusText("Reading what it found…");
            update((m) => {
              const tools = [...(m.tools ?? [])];
              const i = tools.map((t) => t.ok === undefined).lastIndexOf(true);
              if (i >= 0) tools[i] = { ...tools[i], ok: ev.ok, summary: ev.summary, sources: ev.sources, error: ev.error };
              return { ...m, tools };
            });
            break;
          case "reasoning":
            thinkStart ??= Date.now() / 1000;
            setCtx((c) => c && { ...c, live: c.live + 1 });
            setPhase("thinking");
            vizRef.current?.pulse("reasoning");
            update((m) => ({ ...m, reasoning: (m.reasoning ?? "") + ev.text }));
            break;
          case "content": {
            const now = Date.now() / 1000;
            if (firstContent === null) {
              firstContent = now;
              if (thinkStart !== null) setThinkSecs((t) => ({ ...t, [idx]: now - thinkStart! }));
            }
            pieces += 1;
            setCtx((c) => c && { ...c, live: c.live + 1 });
            if (pieces > 3) setLiveTps(Math.round((pieces - 1) / Math.max(0.01, now - firstContent)));
            setPhase("generating");
            vizRef.current?.pulse("content");
            update((m) => ({ ...m, content: m.content + ev.text }));
            break;
          }
          case "done":
            update((m) => ({ ...m, stats: ev.stats, stopped: ev.cancelled }));
            setCtx((c) => c && { ...c, live: 0, completion_tokens: ev.stats.completion_tokens });
            break;
          case "error":
            update((m) => ({ ...m, error: ev.message }));
            break;
        }
      }
    } catch (e) {
      if (ctrl.signal.aborted) update((m) => ({ ...m, stopped: true }));
      else update((m) => ({ ...m, error: (e as Error).message }));
    } finally {
      if (thinkStart !== null && firstContent === null) {
        setThinkSecs((t) => ({ ...t, [idx]: Date.now() / 1000 - thinkStart! }));
      }
      setPhase(null);
      setStatusText(null);
      setLiveTps(null);
      abortRef.current = null;
      refreshConversations();
    }
  };

  const stop = () => {
    abortRef.current?.abort();
    api("/chat/stop", { method: "POST" }).catch(() => {});
  };

  const regenerate = (i: number) => {
    const userIdx = messages.slice(0, i).map((m) => m.role).lastIndexOf("user");
    if (userIdx < 0) return;
    send(messages[userIdx].content, messages.slice(0, userIdx));
  };

  const deleteConversation = async (id: string) => {
    await api(`/conversations/${id}`, { method: "DELETE" }).catch(() => {});
    if (id === convoId) newChat();
    refreshConversations();
  };

  const renameConversation = async (id: string, title: string) => {
    await api(`/conversations/${id}`, { method: "PATCH", json: { title } }).catch(() => {});
    refreshConversations();
  };

  // ---- what the visualisation shows ----
  const vizPhase: VizPhase = !connected ? "offline"
    : phase === "thinking" ? "thinking"
    : phase === "generating" ? "generating"
    : phase === "loading" || state?.status === "loading" || state?.status === "unloading" ? "loading"
    : state?.status === "error" ? "error"
    : state?.status === "ready" ? "idle" : "offline";
  const activity = (system?.gpu?.util ?? 0) / 100;
  const empty = messages.length === 0;
  const placeholder = model ? `Message ${model.name}…` : "Choose a model to start";

  const composer = (
    <Composer
      value={input}
      onChange={setInput}
      onSend={() => send(input)}
      onStop={stop}
      streaming={streaming}
      disabled={!connected || !selected}
      placeholder={placeholder}
      reasoningLevels={model?.reasoning ?? ["off"]}
      reasoning={reasoning}
      onReasoning={setReasoning}
      web={model?.web ? { on: webOn, set: (v) => { setWebOn(v); localStorage.setItem("web", v ? "1" : "0"); } } : null}
      autoFocus
    />
  );

  return (
    <div className="flex h-full">
        <AnimatePresence initial={false}>
          {sidebarOpen && (
            <motion.div
              initial={{ width: 0, opacity: 0 }}
              animate={{ width: 264, opacity: 1 }}
              exit={{ width: 0, opacity: 0 }}
              transition={{ duration: 0.2, ease: "easeOut" }}
              className="h-full overflow-hidden"
            >
              <Sidebar
                conversations={conversations}
                current={convoId}
                onSelect={openConversation}
                onNew={newChat}
                onDelete={deleteConversation}
                onRename={renameConversation}
                onCollapse={() => { setSidebarOpen(false); localStorage.setItem("sidebar", "closed"); }}
              />
            </motion.div>
          )}
        </AnimatePresence>

        <main className="relative flex min-w-0 flex-1 flex-col bg-background">
          <header className="relative z-20 flex h-14 shrink-0 items-center gap-2 px-3">
            {!sidebarOpen && (
              <>
                <Tooltip label="Open sidebar" side="right">
                  <button onClick={() => { setSidebarOpen(true); localStorage.setItem("sidebar", "open"); }}
                    className="rounded-md p-1.5 text-subtle hover:bg-surface-3 hover:text-foreground">
                    <PanelLeftOpen className="h-4 w-4" />
                  </button>
                </Tooltip>
                <div className="mr-2 hidden sm:block"><Logo /></div>
              </>
            )}
            <ModelPicker models={models} selected={selected} state={state} onSelect={selectModel} />
            <StatusPill names={names} phase={phase} liveTps={liveTps} />
            {ctx && !empty && <ContextMeter ctx={ctx} />}
            <div className="ml-auto flex items-center gap-1">
              <Tooltip label={incognito ? "Incognito: not saved, no memory" : "Start an incognito chat (not saved, doesn't use or add to memory)"}>
                <button
                  onClick={() => { if (!incognito) newChat(); setIncognito((v) => !v); }}
                  className={cn(
                    "inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] transition-colors",
                    incognito ? "bg-violet/15 text-[#b9a3ff]" : "text-subtle hover:bg-surface-3 hover:text-foreground",
                  )}
                >
                  <EyeOff className="h-4 w-4" /> <span className="hidden md:inline">Incognito</span>
                </button>
              </Tooltip>
              <Tooltip label="Agent: the model runs code in a sandbox to get a task done">
                <Link href="/agent" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground">
                  <Bot className="h-4 w-4" /> <span className="hidden md:inline">Agent</span>
                </Link>
              </Tooltip>
              <Tooltip label="Roundtable: several personas work on a task together">
                <Link href="/roundtable" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground">
                  <Users className="h-4 w-4" /> <span className="hidden md:inline">Roundtable</span>
                </Link>
              </Tooltip>
              <Tooltip label="Admin: models, system and settings">
                <Link href="/admin" className="inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-subtle transition-colors hover:bg-surface-3 hover:text-foreground">
                  <Gauge className="h-4 w-4" /> <span className="hidden md:inline">Admin</span>
                </Link>
              </Tooltip>
            </div>
          </header>

          {banner && (
            <div className="mx-auto mt-1 w-full max-w-3xl px-4">
              <div className="rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[13px] text-[#ff8a8e]">{banner}</div>
            </div>
          )}

          {empty ? (
            <div className="relative flex flex-1 flex-col items-center justify-center overflow-y-auto px-4 pb-10">
              <div className="dot-grid pointer-events-none absolute inset-0 [mask-image:radial-gradient(ellipse_at_center,black_20%,transparent_70%)]" />
              <div className="relative w-full max-w-5xl">
                <div className="relative mx-auto h-[340px] w-full">
                  <div className="pointer-events-none absolute inset-x-10 inset-y-8 rounded-full bg-gradient-to-r from-cyan/10 via-accent/10 to-violet/15 blur-3xl" />
                  <NeuralViz ref={vizRef} phase={vizPhase} layers={model?.viz.layers} experts={model?.viz.experts ?? 0}
                    active={model?.viz.active_experts} activity={activity} className="relative h-full w-full" />
                  <VizHud phase={vizPhase} liveTps={liveTps} />
                </div>
                <div className="mx-auto mt-6 max-w-3xl">{composer}</div>
              </div>
            </div>
          ) : (
            <>
              <div
                ref={scrollRef}
                onScroll={(e) => {
                  const el = e.currentTarget;
                  stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
                }}
                className="relative flex-1 overflow-y-auto"
              >
                <div className="mx-auto w-full max-w-3xl space-y-7 px-4 pt-8 pb-40">
                  {incognito && (
                    <div className="flex items-center justify-center gap-2 text-xs text-[#b9a3ff]">
                      <EyeOff className="h-3.5 w-3.5" /> Incognito: not saved, memory off
                    </div>
                  )}
                  {messages.map((m, i) => {
                    const live = streaming && i === messages.length - 1;
                    return (
                      <MessageView
                        key={i}
                        message={m}
                        modelName={m.model ? names[m.model] : undefined}
                        streaming={live}
                        phase={live ? phase : null}
                        statusText={live ? statusText : null}
                        thinkingSeconds={thinkSecs[i]}
                        onRegenerate={!streaming && m.role === "assistant" && i === messages.length - 1 ? () => regenerate(i) : undefined}
                      />
                    );
                  })}
                </div>
              </div>
              <div className="pointer-events-none absolute inset-x-0 bottom-0 z-10 bg-gradient-to-t from-black via-black/90 to-transparent pt-10 pb-4">
                <div className="pointer-events-auto mx-auto w-full max-w-3xl px-4">
                  {composer}
                  <p className="mt-2 text-center text-[11px] text-subtle">
                    {model?.uncensored ? "This model has had its refusals removed. Check what it says." : "Models can make mistakes. Check important info."}
                  </p>
                </div>
              </div>
            </>
          )}
        </main>
    </div>
  );
}

export function StatusPill({ names, phase, liveTps }: { names: Record<string, string>; phase: Phase; liveTps: number | null }) {
  const { state, connected } = useLive();
  const loading = state?.status === "loading";
  const now = useNow(loading);
  const d = describeState(state, connected, names);
  const elapsed = loading && state?.load_started ? now - state.load_started : 0;
  const expected = state?.expected_load_s;
  let extra: string | null = null;
  if (loading) extra = expected ? `${fmtDuration(elapsed)} / ~${fmtDuration(expected)}` : fmtDuration(elapsed);
  else if (phase === "generating" && liveTps) extra = `${liveTps} tok/s`;
  else if (phase === "thinking") extra = "reasoning";
  return (
    <Link href="/admin" className="hidden items-center gap-2 rounded-full border border-border bg-surface px-3 py-1 text-xs text-muted transition-colors hover:border-border-strong hover:text-foreground md:inline-flex">
      <StatusDot tone={d.tone} pulse={d.busy} />
      <span className="max-w-[260px] truncate">{d.label}</span>
      {extra && <span className="font-mono text-[11px] text-subtle">{extra}</span>}
      {loading && expected ? (
        <span className="h-1 w-14 overflow-hidden rounded-full bg-surface-3">
          <span className="block h-full rounded-full bg-warning transition-all duration-500" style={{ width: `${Math.min(97, (elapsed / expected) * 100)}%` }} />
        </span>
      ) : null}
    </Link>
  );
}

function VizHud({ phase, liveTps }: { phase: VizPhase; liveTps: number | null }) {
  const { state, models, system } = useLive();
  const m = models.find((x) => x.id === state?.model);
  const label = {
    offline: "No model loaded", idle: "Ready", loading: "Loading weights", thinking: "Reasoning",
    generating: "Generating", error: "Error",
  }[phase];
  return (
    <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between px-2 font-mono text-[10.5px] uppercase tracking-wider text-subtle">
      <div className="flex items-center gap-2">
        <span className={cn("h-1.5 w-1.5 rounded-full",
          phase === "thinking" ? "bg-violet" : phase === "generating" ? "bg-cyan" : phase === "loading" ? "bg-warning" : phase === "idle" ? "bg-success" : "bg-subtle")} />
        {label}{phase === "generating" && liveTps ? ` · ${liveTps} tok/s` : ""}
      </div>
      {m && (
        <div className="text-right">
          {m.viz.layers} layers{m.viz.experts ? ` · ${m.viz.active_experts}/${m.viz.experts} experts per token` : ""} · GPU {system?.gpu?.util ?? 0}%
        </div>
      )}
    </div>
  );
}
