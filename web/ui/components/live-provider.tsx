"use client";

// One connection to the server's event stream (/api/events), shared by the whole app:
// the model's state whenever it changes and a system reading every 2 seconds.
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { api, type DeskbotEvent, type HelpersState, type ModelInfo, type ModelState, type PowerState, type SummaryEvent, type SystemSample } from "@/lib/api";

interface Live {
  connected: boolean;
  state: ModelState | null;
  system: SystemSample | null;
  history: SystemSample[];
  models: ModelInfo[];
  refreshModels: () => Promise<void>;
  helpers: HelpersState | null;
  chatsVersion: number;   // goes up when the server changes the chat list (e.g. the helper named a chat)
  summaryEvent: SummaryEvent | null;   // the latest news about a chat being summarised
  onDeskbot: (fn: (e: DeskbotEvent) => void) => () => void;   // every desk robot event, as it happens
  // a PC shutdown in progress: deadline is when it happens, in this browser's clock (ms). Kept after
  // the connection drops, so the page can say the PC has shut down rather than that it can't reach it.
  shutdown: { deadline: number } | null;
  setPower: (p: PowerState) => void;
}

const LiveContext = createContext<Live | null>(null);
const MAX_HISTORY = 300; // 10 minutes

export function LiveProvider({ children }: { children: React.ReactNode }) {
  const [connected, setConnected] = useState(false);
  const [state, setState] = useState<ModelState | null>(null);
  const [system, setSystem] = useState<SystemSample | null>(null);
  const [history, setHistory] = useState<SystemSample[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [helpers, setHelpers] = useState<HelpersState | null>(null);
  const [chatsVersion, setChatsVersion] = useState(0);
  const [summaryEvent, setSummaryEvent] = useState<SummaryEvent | null>(null);
  const [shutdown, setShutdown] = useState<{ deadline: number } | null>(null);
  const setPower = useCallback((p: PowerState) => {
    setShutdown(p.pending ? { deadline: Date.now() + (p.seconds_left ?? 0) * 1000 } : null);
  }, []);
  const lastModel = useRef<string | null | undefined>(undefined);
  const deskbotListeners = useRef(new Set<(e: DeskbotEvent) => void>());
  const onDeskbot = useCallback((fn: (e: DeskbotEvent) => void) => {
    deskbotListeners.current.add(fn);
    return () => { deskbotListeners.current.delete(fn); };
  }, []);

  const refreshModels = useCallback(async () => {
    try { setModels(await api<ModelInfo[]>("/models")); } catch { /* server down: keep the last list */ }
  }, []);

  useEffect(() => {
    let es: EventSource | null = null;
    let retry: ReturnType<typeof setTimeout>;
    let closed = false;

    const connect = () => {
      api<{ history: SystemSample[] }>("/system").then((d) => setHistory(d.history.slice(-MAX_HISTORY))).catch(() => {});
      refreshModels();
      api<HelpersState>("/helpers").then(setHelpers).catch(() => {});
      api<PowerState>("/power").then(setPower).catch(() => {});
      es = new EventSource("/api/events");
      es.onopen = () => setConnected(true);
      es.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === "state") {
          setState(msg.state);
          if (msg.state.model !== lastModel.current) {
            lastModel.current = msg.state.model;
            refreshModels();
          }
        } else if (msg.type === "helpers") {
          setHelpers(msg.helpers);
        } else if (msg.type === "summary") {
          setSummaryEvent(msg);
        } else if (msg.type === "deskbot") {
          for (const fn of deskbotListeners.current) fn(msg);
        } else if (msg.type === "power") {
          setPower(msg.power);
        } else if (msg.type === "conversations") {
          setChatsVersion((v) => v + 1);
        } else if (msg.type === "system") {
          setSystem(msg.system);
          setHistory((h) => {
            if (h.length && h[h.length - 1].t >= msg.system.t) return h;
            return [...h.slice(-(MAX_HISTORY - 1)), msg.system];
          });
        }
      };
      es.onerror = () => {
        setConnected(false);
        es?.close();
        if (!closed) retry = setTimeout(connect, 3000);
      };
    };
    connect();
    return () => { closed = true; clearTimeout(retry); es?.close(); };
  }, [refreshModels, setPower]);

  const value = useMemo(() => ({ connected, state, system, history, models, refreshModels, helpers, chatsVersion, summaryEvent, onDeskbot, shutdown, setPower }),
    [connected, state, system, history, models, refreshModels, helpers, chatsVersion, summaryEvent, onDeskbot, shutdown, setPower]);
  return <LiveContext.Provider value={value}>{children}</LiveContext.Provider>;
}

export function useLive(): Live {
  const ctx = useContext(LiveContext);
  if (!ctx) throw new Error("useLive must be used inside LiveProvider");
  return ctx;
}
