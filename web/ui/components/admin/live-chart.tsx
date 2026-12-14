"use client";

import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { clockTime } from "@/lib/utils";

export interface Series {
  key: string;
  label: string;
  color: string;
  unit?: string;
  digits?: number;
}

interface Props {
  data: Record<string, number | null>[];
  series: Series[];
  domain?: [number | "auto", number | "auto"];
  height?: number;
  xKey?: string;
}

/** A small, quiet area chart in the Vercel style: hairline grid, soft gradient fills. */
export function LiveChart({ data, series, domain = [0, "auto"], height = 180, xKey = "t" }: Props) {
  return (
    <div style={{ height }} className="w-full">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={data} margin={{ top: 6, right: 4, bottom: 0, left: -18 }}>
          <defs>
            {series.map((s) => (
              <linearGradient key={s.key} id={`fill-${s.key}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={s.color} stopOpacity={0.28} />
                <stop offset="100%" stopColor={s.color} stopOpacity={0} />
              </linearGradient>
            ))}
          </defs>
          <CartesianGrid stroke="#1f1f1f" vertical={false} />
          <XAxis
            dataKey={xKey}
            tickFormatter={(t: number) => clockTime(t)}
            stroke="#3a3a3a"
            tick={{ fill: "#6b6b6b", fontSize: 10 }}
            tickLine={false}
            axisLine={false}
            minTickGap={48}
          />
          <YAxis
            domain={domain}
            stroke="#3a3a3a"
            tick={{ fill: "#6b6b6b", fontSize: 10 }}
            tickLine={false}
            axisLine={false}
            width={44}
            allowDecimals={false}
          />
          <Tooltip
            cursor={{ stroke: "#2e2e2e" }}
            contentStyle={{ background: "#0a0a0a", border: "1px solid #2e2e2e", borderRadius: 8, fontSize: 12 }}
            labelStyle={{ color: "#a1a1a1", marginBottom: 4 }}
            labelFormatter={(t) => clockTime(Number(t))}
            formatter={(v, name) => {
              const s = series.find((x) => x.label === name);
              const n = typeof v === "number" ? v.toFixed(s?.digits ?? 0) : String(v);
              return [`${n}${s?.unit ?? ""}`, name];
            }}
          />
          {series.map((s) => (
            <Area
              key={s.key}
              type="monotone"
              dataKey={s.key}
              name={s.label}
              stroke={s.color}
              strokeWidth={1.5}
              fill={`url(#fill-${s.key})`}
              isAnimationActive={false}
              connectNulls
              dot={false}
            />
          ))}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}

export function Legend({ series }: { series: Series[] }) {
  return (
    <div className="flex flex-wrap items-center gap-3">
      {series.map((s) => (
        <span key={s.key} className="inline-flex items-center gap-1.5 text-[11px] text-muted">
          <span className="h-2 w-2 rounded-sm" style={{ background: s.color }} />
          {s.label}
        </span>
      ))}
    </div>
  );
}
