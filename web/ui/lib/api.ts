// Types and helpers for the FastAPI server (web/server), reached through /api.

export type Status = "idle" | "loading" | "ready" | "unloading" | "error";

export interface ModelState {
  status: Status;
  model: string | null;
  config: Record<string, number> | null;
  pid: number | null;
  since: number;
  error: string | null;
  load_started: number | null;
  expected_load_s: number | null;
  vram_before_gb: number | null;
  vram_model_gb: number | null;
  active: string | null;
  queued: number;
  idle_s: number | null;
  loaded_at: number | null;
  last_unload: {
    model: string; reason: string; how: string; verified: boolean;
    freed_gb: number | null; vram_now_gb: number | null; seconds: number; t: number;
  } | null;
}

export interface GpuInfo {
  name: string; util: number | null; mem_util: number | null;
  vram_used_gb: number | null; vram_total_gb: number | null; temp_c: number | null;
  power_w: number | null; power_limit_w: number | null; fan: number | null;
  clock_mhz: number | null; mem_clock_mhz: number | null;
}

export interface SystemSample {
  t: number; cpu: number; cpu_cores: number[]; cpu_count: number; load: number[];
  ram_used_gb: number; ram_total_gb: number; ram_cache_gb: number; swap_used_gb: number;
  disk_used_gb: number; disk_total_gb: number; net_rx_mbps: number; net_tx_mbps: number;
  uptime_s: number; gpu: GpuInfo | null;
  worker: { pid: number; rss_gb: number; cpu: number; threads: number } | null;
}

export interface ConfigField {
  key: string; label: string; type: "int" | "float" | "select";
  min?: number; max?: number; step?: number; options?: number[];
  default: number; help?: string; reload?: boolean;
}

export interface ModelInfo {
  id: string; name: string; tagline: string; backend: string; project: string; description: string;
  params: string; quant: string; est_vram_gb: number; est_ram_gb: number;
  reasoning: string[]; default_reasoning: string; uncensored: boolean;
  web: boolean;   // may search the web (only non-abliterated models)
  viz: { layers: number; experts: number; active_experts: number };
  config: ConfigField[]; values: Record<string, number>; loaded: boolean; last_load_s: number | null;
}

export interface Settings {
  startup_model: string | null; default_model: string; idle_unload_minutes: number;
  save_conversations: boolean; system_prompt: string; model_config: Record<string, Record<string, number>>;
  helpers_enabled: boolean; helper_threads: number; memory_enabled: boolean; smart_titles: boolean;
}

export interface HelpersState {
  status: "stopped" | "loading" | "ready" | "error";
  pid: number | null; error: string | null; load_seconds: number | null; since: number; threads: number | null;
  queued: number; running: string | null;
  stats: { embed: { count: number; seconds: number }; complete: { count: number; seconds: number; tokens: number } };
  last_job: { op: string; seconds: number; t: number } | null;
  models: { role: string; name: string; quant: string; size_gb: number; does: string }[];
  process: { rss_gb: number; cpu: number; threads: number } | null;
}

export interface Fact { id: string; text: string; t: number; source: string | null; how: string; source_title?: string | null }
export interface SearchHit { id: string; title: string; updated: number; score: number; snippet: string; message: number; role: string }

export interface GenStats {
  prompt_tokens: number | null; completion_tokens: number; ttft: number; seconds: number;
  tokens_per_second: number | null;
}

export interface Message {
  role: "user" | "assistant";
  content: string;
  reasoning?: string;
  model?: string;
  stats?: GenStats | null;
  stopped?: boolean;
  error?: string;
  memories?: string[];
  t?: number;
  tools?: ToolUse[];   // web lookups made for this reply
}

export interface ToolUse {
  name: string;
  label: string;
  arguments?: Record<string, unknown>;
  ok?: boolean;
  summary?: string | null;
  sources?: { title: string; url: string }[];
  error?: string | null;
}

export interface ConversationSummary { id: string; title: string; model: string | null; updated: number; messages: number }
export interface ContextInfo {
  prompt_tokens: number; budget: number; window: number; max_tokens: number; dropped: number;
  summarized: number; summarizing?: boolean; completion_tokens?: number | null; estimated?: boolean;
}
export interface Conversation {
  id: string; title: string; model: string; created: number; updated: number; messages: Message[];
  context?: ContextInfo; summary?: { covers: number; t: number };
}
export interface SummaryEvent { key: string; status: "running" | "done" | "failed"; covers?: number; estimate?: number | null }

export interface PerfEntry extends GenStats { t: number; model: string; reasoning: string; cancelled: boolean }
export interface PerfSummary { requests: number; avg_tps: number; median_tps: number; best_tps: number; avg_ttft: number; tokens: number }
export interface ActivityEvent { t: number; kind: string; message: string; model?: string; [k: string]: unknown }

export type ChatEvent =
  | { type: "start"; conversation_id: string | null; model: string; reasoning: string; saved: boolean; web?: boolean; memories?: { id: string; text: string }[] }
  | { type: "tool_call"; name: string; label: string; arguments: Record<string, unknown> }
  | { type: "tool_result"; name: string; ok: boolean; summary: string | null; sources: { title: string; url: string }[]; seconds: number; error: string | null }
  | { type: "status"; status: "loading" | "queued" | "generating"; message?: string; model?: string; expected_s?: number | null }
  | ({ type: "context" } & ContextInfo)
  | { type: "reasoning" | "content"; text: string }
  | { type: "done"; stats: GenStats; cancelled: boolean }
  | { type: "error"; message: string };

export class ApiError extends Error {}

export async function api<T>(path: string, init?: RequestInit & { json?: unknown }): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: { "content-type": "application/json", ...(init?.headers ?? {}) },
    body: init?.json !== undefined ? JSON.stringify(init.json) : init?.body,
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json() as Promise<T>;
}

// ---- roundtable ----
export interface Persona { id: string; name: string; role: string; icon: string; color: string; prompt: string; builtin?: boolean }

export interface RoundtableTurn {
  kind: "turn"; speaker: string; speaker_name?: string; content: string; reasoning?: string; stats?: GenStats | null;
  t?: number; from?: string | null; task?: string | null; to?: string; handoff?: string; final?: boolean;
}
export type RoundtableEntry = RoundtableTurn | { kind: "user"; text: string; t?: number };

export interface RoundtableSummary {
  id: string; title: string; model: string; updated: number; turns: number; finished: boolean;
  seats: { name: string; color: string; icon: string }[];
}
export interface RoundtableRecord {
  id: string; title: string; task: string; model: string; seats: Persona[]; reasoning: string; max_turns: number;
  created: number; updated: number; log: RoundtableEntry[]; final: { speaker: string; text: string } | null; reason: string;
}

export type RoundtableEvent =
  | { type: "start"; run_id: string; model: string; saved: boolean }
  | { type: "turn"; index: number; speaker: string; last: boolean; from: string | null; task: string | null }
  | { type: "handoff"; from: string; to: string; task: string; auto: boolean }
  | { type: "user"; text: string }
  | { type: "final"; speaker: string; text: string }
  | { type: "end"; reason: "final" | "turns" | "stopped" | "error" | "closed" }
  | Exclude<ChatEvent, { type: "start" | "tool_call" | "tool_result" }>;

/** POST a chat request and yield the server-sent events as they arrive. */
export function streamChat(body: unknown, signal: AbortSignal): AsyncGenerator<ChatEvent> {
  return streamEvents<ChatEvent>("/api/chat", body, signal);
}

export async function* streamEvents<T>(url: string, body: unknown, signal: AbortSignal): AsyncGenerator<T> {
  const res = await fetch(url, {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new ApiError(detail);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let i: number;
    while ((i = buf.indexOf("\n\n")) !== -1) {
      const chunk = buf.slice(0, i);
      buf = buf.slice(i + 2);
      for (const line of chunk.split("\n")) {
        if (line.startsWith("data: ")) yield JSON.parse(line.slice(6)) as T;
      }
    }
  }
}

// ---- agent ----
export type SandboxMode = "workspace" | "read-only";
export interface AgentInfo {
  model: string; mode: SandboxMode; abliterated: boolean;
  tools: { name: string; needs_approval: boolean }[];
  limits: { timeout_s: number; memory_gb: number; file_mb: number; scratch_mb: number };
}
export interface ToolResult { exit_code: number | null; output: string; seconds: number; timed_out?: boolean; truncated?: boolean; denied?: boolean }
export interface AgentCall { id: string; name: string; arguments: Record<string, unknown>; result?: ToolResult }
export interface AgentStep { kind: "step"; content: string; reasoning?: string; stats?: GenStats | null; calls: AgentCall[]; answer?: boolean; t?: number }
export interface AgentRunSummary { id: string; title: string; model: string; mode: SandboxMode; updated: number; steps: number; calls: number; answered: boolean }
export interface AgentRecord {
  id: string; title: string; task: string; model: string; mode: SandboxMode; created: number; updated: number;
  log: AgentStep[]; answer: string | null; reason: string;
}
export interface WorkspaceFile { path: string; size: number; modified: number }

export type AgentEvent =
  | { type: "start"; run_id: string; model: string; mode: SandboxMode; tools: { name: string; needs_approval: boolean }[] }
  | { type: "step"; index: number; last: boolean }
  | { type: "tool_call"; call_id: string; name: string; arguments: Record<string, unknown>; needs_approval: boolean }
  | { type: "tool_running"; call_id: string }
  | ({ type: "tool_result"; call_id: string } & ToolResult)
  | { type: "answer"; text: string }
  | { type: "end"; reason: "answered" | "steps" | "stopped" | "error" | "closed" }
  | Exclude<ChatEvent, { type: "start" | "tool_call" | "tool_result" }>;

// ---- desk robots ----
export interface DeskbotRobot {
  ip: string;
  name: string | null;
  first_seen: number | null;
  last_seen: number | null;
  last_call?: string;
  messages: number;
  summarised: number;
  busy: "thinking" | "searching" | "replying" | null;
  online: boolean;
  personality?: boolean;
}
export interface DeskbotActivity {
  event: "seen" | "refused" | "ask" | "reply" | "status" | "waiting" | "cleared" | "tool";
  tools?: string[];
  t: number;
  robot: string;
  name?: string | null;
  call?: string;
  text?: string;
  error?: string | null;
  status?: string;
  message?: string;
  tokens?: number | null;
  seconds?: number | null;
  by?: string;
}
export type DeskbotEvent = ({ type: "deskbot" } & DeskbotActivity) | { type: "deskbot"; event: "token"; t: number; robot: string; text: string };
export interface DeskbotOverview {
  port: number;
  model: string;
  model_name: string;
  online_s: number;
  robots: DeskbotRobot[];
  activity: DeskbotActivity[];
}
export interface DeskbotRecord {
  ip: string;
  name: string | null;
  first_seen: number;
  last_seen: number;
  messages: { role: "user" | "assistant"; content: string; t?: number; tools?: string[] }[];
  summary: { text: string; covers: number } | null;
  busy: "thinking" | "searching" | "replying" | null;
  personality?: string | null;
}
export interface DeskbotPersonality { default: string; rules: string; max_chars: number }
export interface DeskbotPrompt { prompt: string; messages_after: number; stamp: string }

// ---- the PC's power ----
export interface PowerState {
  pending: boolean;            // a shutdown has been started and not cancelled
  at: number | null;           // when Windows shuts down (server time, seconds)
  seconds_left: number | null;
}
