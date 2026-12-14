"use client";

import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { api, type PerfEntry, type PerfSummary } from "@/lib/api";
import { fmtNum, timeAgo } from "@/lib/utils";
import { useLive } from "../live-provider";
import { Badge, Card } from "../ui";

const COLORS = ["#3291ff", "#8b5cf6", "#50e3c2", "#f5a524"];

export function PerfPanel() {
  const { models, state } = useLive();
  const [data, setData] = useState<{ entries: PerfEntry[]; summary: Record<string, PerfSummary> } | null>(null);

  // refresh when a reply finishes (the active request goes back to null)
  const active = state?.active;
  useEffect(() => {
    if (active) return;
    api<{ entries: PerfEntry[]; summary: Record<string, PerfSummary> }>("/perf").then(setData).catch(() => {});
  }, [active]);

  const names = useMemo(() => Object.fromEntries(models.map((m) => [m.id, m.name])), [models]);
  const byModel = useMemo(() => {
    const out: Record<string, { i: number; tps: number; tokens: number; ttft: number; t: number }[]> = {};
    (data?.entries ?? []).forEach((e, i) => {
      if (e.cancelled || !e.tokens_per_second) return;
      (out[e.model] ??= []).push({ i, tps: e.tokens_per_second, tokens: e.completion_tokens, ttft: e.ttft, t: e.t });
    });
    return out;
  }, [data]);

  if (!data) return <Card className="p-8 text-center text-sm text-muted">Loading…</Card>;
  const recent = [...data.entries].reverse().slice(0, 30);

  return (
    <div className="space-y-4">
      <div className="grid gap-4 md:grid-cols-2">
        {models.map((m, mi) => {
          const s = data.summary[m.id];
          return (
            <Card key={m.id} className="p-5">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 rounded-sm" style={{ background: COLORS[mi % COLORS.length] }} />
                  <span className="font-medium">{m.name}</span>
                </div>
                <Badge>{s ? `${s.requests} replies` : "no data yet"}</Badge>
              </div>
              <div className="mt-4 grid grid-cols-4 gap-3">
                <Big k="Average" v={s ? fmtNum(s.avg_tps, 1) : "—"} unit="tok/s" />
                <Big k="Best" v={s ? fmtNum(s.best_tps, 1) : "—"} unit="tok/s" />
                <Big k="First token" v={s ? fmtNum(s.avg_ttft, 2) : "—"} unit="s avg" />
                <Big k="Generated" v={s ? fmtNum(s.tokens) : "—"} unit="tokens" />
              </div>
            </Card>
          );
        })}
      </div>

      <Card className="p-4">
        <div className="mb-3 text-sm font-medium">Speed per reply</div>
        {Object.keys(byModel).length === 0 ? (
          <div className="py-12 text-center text-sm text-subtle">Send a few messages and their speed shows up here.</div>
        ) : (
          <div className="h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
                <CartesianGrid stroke="#1f1f1f" />
                <XAxis dataKey="tokens" type="number" name="Tokens" stroke="#3a3a3a" tick={{ fill: "#6b6b6b", fontSize: 10 }}
                  tickLine={false} axisLine={false} label={{ value: "reply length (tokens)", position: "insideBottom", offset: -2, fill: "#6b6b6b", fontSize: 10 }} />
                <YAxis dataKey="tps" type="number" name="tok/s" stroke="#3a3a3a" tick={{ fill: "#6b6b6b", fontSize: 10 }} tickLine={false} axisLine={false} />
                <ZAxis range={[36, 36]} />
                <Tooltip
                  cursor={{ stroke: "#2e2e2e" }}
                  contentStyle={{ background: "#0a0a0a", border: "1px solid #2e2e2e", borderRadius: 8, fontSize: 12 }}
                  formatter={(v, n) => [typeof v === "number" ? v.toFixed(1) : String(v), n]}
                />
                {models.map((m, mi) => byModel[m.id] && (
                  <Scatter key={m.id} name={m.name} data={byModel[m.id]} fill={COLORS[mi % COLORS.length]} fillOpacity={0.8} isAnimationActive={false} />
                ))}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      <Card className="overflow-hidden">
        <div className="border-b border-border px-4 py-3 text-sm font-medium">Recent replies</div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-[13px]">
            <thead className="text-xs text-subtle">
              <tr className="border-b border-border">
                {["When", "Model", "Reasoning", "Prompt", "Reply", "First token", "Time", "Speed"].map((h) => (
                  <th key={h} className="px-4 py-2 font-normal">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="font-mono text-xs">
              {recent.map((e, i) => (
                <tr key={i} className="border-b border-border/60 last:border-0 hover:bg-surface-2">
                  <td className="px-4 py-2 font-sans text-muted">{timeAgo(e.t)}</td>
                  <td className="px-4 py-2 font-sans">{names[e.model] ?? e.model}</td>
                  <td className="px-4 py-2 text-muted">{e.reasoning}</td>
                  <td className="px-4 py-2 text-muted">{fmtNum(e.prompt_tokens)}</td>
                  <td className="px-4 py-2">{fmtNum(e.completion_tokens)}{e.cancelled && <span className="ml-1.5 font-sans text-warning">stopped</span>}</td>
                  <td className="px-4 py-2 text-muted">{e.ttft.toFixed(2)}s</td>
                  <td className="px-4 py-2 text-muted">{e.seconds.toFixed(1)}s</td>
                  <td className="px-4 py-2 text-foreground">{e.tokens_per_second ? `${e.tokens_per_second.toFixed(1)} tok/s` : "—"}</td>
                </tr>
              ))}
              {recent.length === 0 && (
                <tr><td colSpan={8} className="px-4 py-8 text-center font-sans text-subtle">Nothing yet.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

function Big({ k, v, unit }: { k: string; v: string; unit: string }) {
  return (
    <div>
      <div className="text-[11px] text-subtle">{k}</div>
      <div className="mt-1 font-mono text-xl font-medium tracking-tight">{v}</div>
      <div className="text-[11px] text-subtle">{unit}</div>
    </div>
  );
}
