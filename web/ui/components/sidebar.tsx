"use client";

import { Check, Gauge, Loader2, MessageSquare, PanelLeftClose, Pencil, Plus, Search, Sparkles, Trash2, X } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { api, type ConversationSummary, type SearchHit } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useLive } from "./live-provider";
import { Kbd, Tooltip } from "./ui";

function group(items: ConversationSummary[]) {
  const now = new Date();
  const day = 86400;
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  const groups: [string, ConversationSummary[]][] = [["Today", []], ["Yesterday", []], ["Previous 7 days", []], ["Older", []]];
  for (const c of items) {
    const i = c.updated >= startToday ? 0 : c.updated >= startToday - day ? 1 : c.updated >= startToday - 7 * day ? 2 : 3;
    groups[i][1].push(c);
  }
  return groups.filter(([, list]) => list.length);
}

export function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="relative h-6 w-6 overflow-hidden rounded-md bg-gradient-to-br from-cyan via-accent to-violet">
        <div className="absolute inset-[2px] rounded-[5px] bg-black/80" />
        <div className="absolute inset-0 flex items-center justify-center">
          <div className="h-2 w-2 rounded-full bg-gradient-to-br from-cyan to-violet shadow-[0_0_10px_rgba(80,227,194,0.8)]" />
        </div>
      </div>
      <span className="text-[15px] font-semibold tracking-tight">SamGPT</span>
    </div>
  );
}

interface Props {
  conversations: ConversationSummary[];
  current: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onCollapse?: () => void;
}

export function Sidebar({ conversations, current, onSelect, onNew, onDelete, onRename, onCollapse }: Props) {
  const { system, state, helpers } = useLive();
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);
  const canSearch = helpers?.status === "ready";

  // search by meaning (CPU embeddings) once the query is a few letters long
  useEffect(() => {
    const q = query.trim();
    if (q.length < 3 || !canSearch) { setHits(null); return; }
    setSearching(true);
    const ctrl = new AbortController();
    const t = setTimeout(() => {
      api<SearchHit[]>(`/search?q=${encodeURIComponent(q)}`, { signal: ctrl.signal })
        .then(setHits).catch(() => {}).finally(() => setSearching(false));
    }, 300);
    return () => { clearTimeout(t); ctrl.abort(); };
  }, [query, canSearch]);
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const filtered = useMemo(
    () => conversations.filter((c) => c.title.toLowerCase().includes(query.toLowerCase())),
    [conversations, query],
  );
  const gpu = system?.gpu;
  const vramPct = gpu?.vram_used_gb && gpu.vram_total_gb ? (gpu.vram_used_gb / gpu.vram_total_gb) * 100 : 0;

  return (
    <aside className="flex h-full w-[264px] shrink-0 flex-col border-r border-border bg-surface">
      <div className="flex h-14 items-center justify-between px-4">
        <Logo />
        {onCollapse && (
          <Tooltip label="Close sidebar" side="right">
            <button onClick={onCollapse} className="rounded-md p-1.5 text-subtle hover:bg-surface-3 hover:text-foreground">
              <PanelLeftClose className="h-4 w-4" />
            </button>
          </Tooltip>
        )}
      </div>

      <div className="space-y-2 px-3">
        <button
          onClick={onNew}
          className="flex h-9 w-full items-center gap-2 rounded-lg border border-border-strong bg-surface-2 px-3 text-sm font-medium text-foreground transition-colors hover:bg-surface-3"
        >
          <Plus className="h-4 w-4" /> New chat
          <span className="ml-auto"><Kbd>⇧⌘O</Kbd></span>
        </button>
        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-subtle" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={canSearch ? "Search chats by meaning" : "Search chats"}
            className="h-8 w-full rounded-lg border border-transparent bg-transparent pl-8 pr-2 text-[13px] text-foreground placeholder:text-subtle focus:border-border-strong focus:bg-surface-2 focus:outline-none"
          />
        </div>
      </div>

      <nav className="mt-3 flex-1 overflow-y-auto px-2 pb-4">
        {query.trim().length >= 3 && canSearch && (
          <div className="mb-4">
            <div className="flex items-center gap-1.5 px-2.5 pb-1 text-[11px] font-medium text-subtle">
              <Sparkles className="h-3 w-3" /> Found in messages
              {searching && <Loader2 className="h-3 w-3 animate-spin" />}
            </div>
            {hits?.length === 0 && !searching && <div className="px-2.5 py-1 text-xs text-subtle">Nothing close.</div>}
            {hits?.map((h) => (
              <button key={h.id} onClick={() => onSelect(h.id)}
                className={cn("block w-full rounded-lg px-2.5 py-2 text-left transition-colors hover:bg-surface-2",
                  h.id === current && "bg-surface-3")}>
                <div className="truncate text-[13px] text-foreground">{h.title}</div>
                <div className="mt-0.5 line-clamp-2 text-[11.5px] leading-snug text-subtle">
                  <span className="text-muted">{h.role === "user" ? "You" : "Model"}:</span> {h.snippet}
                </div>
              </button>
            ))}
          </div>
        )}
        {filtered.length === 0 && !(hits && hits.length) && (
          <div className="px-3 py-8 text-center text-xs text-subtle">
            {query ? "No chats match." : "Your chats will appear here."}
          </div>
        )}
        {query.trim().length >= 3 && canSearch && filtered.length > 0 && (
          <div className="px-2.5 pb-1 text-[11px] font-medium text-subtle">Titles</div>
        )}
        {group(filtered).map(([label, list]) => (
          <div key={label} className="mb-4">
            <div className="px-2.5 pb-1 text-[11px] font-medium text-subtle">{label}</div>
            {list.map((c) => (
              <div
                key={c.id}
                className={cn(
                  "group relative flex items-center rounded-lg text-[13.5px] transition-colors",
                  c.id === current ? "bg-surface-3 text-foreground" : "text-muted hover:bg-surface-2 hover:text-foreground",
                )}
              >
                {editing === c.id ? (
                  <form
                    className="flex w-full items-center gap-1 px-1.5 py-1"
                    onSubmit={(e) => { e.preventDefault(); onRename(c.id, draft); setEditing(null); }}
                  >
                    <input autoFocus value={draft} onChange={(e) => setDraft(e.target.value)}
                      onKeyDown={(e) => e.key === "Escape" && setEditing(null)}
                      className="h-7 min-w-0 flex-1 rounded-md border border-border-strong bg-black px-2 text-[13px] focus:outline-none" />
                    <button type="submit" className="p-1 text-muted hover:text-foreground"><Check className="h-3.5 w-3.5" /></button>
                    <button type="button" onClick={() => setEditing(null)} className="p-1 text-muted hover:text-foreground"><X className="h-3.5 w-3.5" /></button>
                  </form>
                ) : (
                  <>
                    <button onClick={() => onSelect(c.id)} className="flex min-w-0 flex-1 items-center gap-2 px-2.5 py-2 text-left">
                      <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-50" />
                      <span className="truncate">{c.title}</span>
                    </button>
                    <div className="absolute right-1 hidden items-center gap-0.5 rounded-md bg-gradient-to-l from-surface-3 via-surface-3 to-transparent pl-4 group-hover:flex">
                      <button onClick={() => { setEditing(c.id); setDraft(c.title); }} className="rounded p-1 text-subtle hover:text-foreground" aria-label="Rename">
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                      <button onClick={() => onDelete(c.id)} className="rounded p-1 text-subtle hover:text-[#ff8a8e]" aria-label="Delete">
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>
        ))}
      </nav>

      <Link href="/admin" className="group m-3 rounded-xl border border-border bg-surface-2 p-3 transition-colors hover:border-border-strong hover:bg-surface-3">
        <div className="flex items-center gap-2 text-[13px] font-medium text-foreground">
          <Gauge className="h-4 w-4 text-muted group-hover:text-foreground" /> Admin
          <span className="ml-auto font-mono text-[11px] text-subtle">{state?.status ?? "offline"}</span>
        </div>
        <div className="mt-2.5 space-y-1.5">
          <div className="flex justify-between font-mono text-[10.5px] text-subtle">
            <span>VRAM</span>
            <span>{gpu?.vram_used_gb?.toFixed(1) ?? "—"} / {gpu?.vram_total_gb?.toFixed(0) ?? "—"} GB</span>
          </div>
          <div className="h-1 overflow-hidden rounded-full bg-surface-3">
            <div className="h-full rounded-full bg-gradient-to-r from-cyan via-accent to-violet transition-all duration-700" style={{ width: `${vramPct}%` }} />
          </div>
          <div className="flex justify-between font-mono text-[10.5px] text-subtle">
            <span>GPU {gpu?.util ?? "—"}%</span>
            <span>{gpu?.temp_c ?? "—"}°C</span>
            <span>CPU {system?.cpu?.toFixed(0) ?? "—"}%</span>
          </div>
        </div>
      </Link>
    </aside>
  );
}
