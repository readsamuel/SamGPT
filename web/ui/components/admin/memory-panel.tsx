"use client";

import { BookMarked, Plus, Search, Trash2 } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, type Fact, type Settings } from "@/lib/api";
import { timeAgo } from "@/lib/utils";
import { useLive } from "../live-provider";
import { Badge, Button, Card, Switch } from "../ui";
import { ErrorBox } from "./models-panel";

export function MemoryPanel({ settings, onSettings }: { settings: Settings | null; onSettings: (s: Settings) => void }) {
  const { helpers, chatsVersion } = useLive();
  const [facts, setFacts] = useState<Fact[] | null>(null);
  const [text, setText] = useState("");
  const [filter, setFilter] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);

  const load = useCallback(() => { api<Fact[]>("/memory").then(setFacts).catch(() => {}); }, []);
  // reload after each helper job finishes, since that's when new facts appear
  const jobs = (helpers?.stats.complete.count ?? 0) + (helpers?.stats.embed.count ?? 0);
  useEffect(load, [load, jobs, chatsVersion]);

  const shown = useMemo(
    () => (facts ?? []).filter((f) => f.text.toLowerCase().includes(filter.toLowerCase())),
    [facts, filter],
  );

  const add = async () => {
    setError(null);
    try {
      await api("/memory", { method: "POST", json: { text } });
      setText("");
      load();
    } catch (e) { setError((e as Error).message); }
  };
  const remove = async (id: string) => {
    setFacts((fs) => fs?.filter((f) => f.id !== id) ?? null);
    await api(`/memory/${id}`, { method: "DELETE" }).catch(() => {});
  };
  const clear = async () => {
    await api("/memory", { method: "DELETE" });
    setConfirmClear(false);
    load();
  };
  const toggle = async (v: boolean) => {
    onSettings(await api<Settings>("/settings", { method: "PUT", json: { memory_enabled: v } }));
  };

  return (
    <div className="space-y-4">
      <Card className="flex flex-wrap items-center justify-between gap-4 p-5">
        <div className="max-w-2xl">
          <div className="font-medium">Memory</div>
          <p className="mt-1 text-[13px] text-muted">
            After each reply in a saved chat, the CPU helper picks out lasting facts you mentioned about yourself.
            Before each reply, the facts closest in meaning to your message are given to the model.
            Incognito chats are never used. Deleting a chat deletes what was learned from it.
          </p>
        </div>
        <Switch checked={!!settings?.memory_enabled} disabled={!settings} onCheckedChange={toggle} />
      </Card>

      {helpers?.status !== "ready" && (
        <ErrorBox text="The CPU helpers aren't running, so memory can't be used or added to. Turn them on in the Models tab." />
      )}

      <Card className="p-4">
        <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); if (text.trim()) add(); }}>
          <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Add a fact, e.g. The user prefers metric units."
            className="h-9 min-w-0 flex-1 rounded-lg border border-border-strong bg-surface-2 px-3 text-sm placeholder:text-subtle focus:border-accent focus:outline-none" />
          <Button size="md" variant="primary" type="submit" disabled={!text.trim() || helpers?.status !== "ready"}>
            <Plus className="h-4 w-4" /> Add
          </Button>
        </form>
        {error && <p className="mt-2 text-xs text-[#ff8a8e]">{error}</p>}
      </Card>

      <Card className="overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
          <div className="flex items-center gap-2 text-sm font-medium">
            <BookMarked className="h-4 w-4 text-[#b9a3ff]" /> {facts?.length ?? 0} {facts?.length === 1 ? "fact" : "facts"}
          </div>
          <div className="flex items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-subtle" />
              <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Filter"
                className="h-8 w-44 rounded-lg border border-border-strong bg-surface-2 pl-8 pr-2 text-[13px] placeholder:text-subtle focus:border-accent focus:outline-none" />
            </div>
            {confirmClear ? (
              <>
                <Button size="sm" variant="ghost" onClick={() => setConfirmClear(false)}>Cancel</Button>
                <Button size="sm" variant="danger" onClick={clear}>Delete all</Button>
              </>
            ) : (
              <Button size="sm" variant="ghost" disabled={!facts?.length} onClick={() => setConfirmClear(true)}>Clear</Button>
            )}
          </div>
        </div>
        <div className="divide-y divide-border">
          {facts && shown.length === 0 && (
            <div className="px-4 py-10 text-center text-sm text-subtle">
              {facts.length ? "No facts match." : "Nothing remembered yet. Mention something about yourself in a chat."}
            </div>
          )}
          {shown.map((f) => (
            <div key={f.id} className="group flex items-start gap-3 px-4 py-3">
              <div className="min-w-0 flex-1">
                <div className="text-sm">{f.text}</div>
                <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-subtle">
                  <Badge tone={f.how === "added" ? "blue" : "violet"}>{f.how === "added" ? "added by you" : "learned"}</Badge>
                  <span>{timeAgo(f.t)}</span>
                  {f.source && (f.source_title
                    ? <>from <Link href={`/?c=${f.source}`} className="text-muted underline-offset-2 hover:text-foreground hover:underline">{f.source_title}</Link></>
                    : <span>from a deleted chat</span>)}
                </div>
              </div>
              <button onClick={() => remove(f.id)} aria-label="Forget"
                className="rounded p-1.5 text-subtle opacity-0 transition-opacity hover:text-[#ff8a8e] group-hover:opacity-100">
                <Trash2 className="h-4 w-4" />
              </button>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
