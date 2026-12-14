"use client";

import { Cpu, HardDrive, MemoryStick, Network, Thermometer, Timer, Zap } from "lucide-react";
import { useMemo } from "react";
import { cn, fmtDuration, fmtGb, fmtNum } from "@/lib/utils";
import { useLive } from "../live-provider";
import { NeuralViz, type VizPhase } from "../neural-viz";
import { Badge, Card, StatusDot, describeState } from "../ui";
import { Legend, LiveChart, type Series } from "./live-chart";

export function Meter({ value, max, tone = "blue", className }: { value: number | null | undefined; max: number | null | undefined; tone?: "blue" | "violet" | "cyan" | "amber" | "red" | "green"; className?: string }) {
  const pct = value != null && max ? Math.min(100, (value / max) * 100) : 0;
  const color = { blue: "bg-accent", violet: "bg-violet", cyan: "bg-cyan", amber: "bg-warning", red: "bg-danger", green: "bg-success" }[tone];
  return (
    <div className={cn("h-1.5 w-full overflow-hidden rounded-full bg-surface-3", className)}>
      <div className={cn("h-full rounded-full transition-[width] duration-700", color)} style={{ width: `${pct}%` }} />
    </div>
  );
}

function Stat({ icon: Icon, label, value, sub, children }: { icon: React.ElementType; label: string; value: React.ReactNode; sub?: React.ReactNode; children?: React.ReactNode }) {
  return (
    <Card className="p-4">
      <div className="flex items-center gap-2 text-xs text-muted">
        <Icon className="h-3.5 w-3.5" /> {label}
      </div>
      <div className="mt-2 font-mono text-2xl font-medium tracking-tight text-foreground">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-subtle">{sub}</div>}
      {children && <div className="mt-3">{children}</div>}
    </Card>
  );
}

function ChartCard({ title, series, children, right }: { title: string; series: Series[]; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <Card className="p-4">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="text-sm font-medium text-foreground">{title}</div>
        <div className="flex items-center gap-3">{right}<Legend series={series} /></div>
      </div>
      {children}
    </Card>
  );
}

const S = {
  gpu: { key: "gpu", label: "GPU", color: "#3291ff", unit: "%" },
  vram: { key: "vram", label: "VRAM", color: "#8b5cf6", unit: " GB", digits: 1 },
  cpu: { key: "cpu", label: "CPU", color: "#50e3c2", unit: "%" },
  ram: { key: "ram", label: "RAM", color: "#f5a524", unit: " GB", digits: 1 },
  temp: { key: "temp", label: "Temp", color: "#e5484d", unit: "°C" },
  power: { key: "power", label: "Power", color: "#f5a524", unit: " W" },
  rx: { key: "rx", label: "Down", color: "#3291ff", unit: " Mb/s", digits: 1 },
  tx: { key: "tx", label: "Up", color: "#50e3c2", unit: " Mb/s", digits: 1 },
} satisfies Record<string, Series>;

export function Overview() {
  const { system, history, state, models, connected } = useLive();
  const names = useMemo(() => Object.fromEntries(models.map((m) => [m.id, m.name])), [models]);
  const model = models.find((m) => m.id === state?.model);
  const g = system?.gpu;
  const d = describeState(state, connected, names);

  const data = useMemo(() => history.map((h) => ({
    t: h.t, gpu: h.gpu?.util ?? null, vram: h.gpu?.vram_used_gb ?? null, cpu: h.cpu, ram: h.ram_used_gb,
    temp: h.gpu?.temp_c ?? null, power: h.gpu?.power_w ?? null, rx: h.net_rx_mbps, tx: h.net_tx_mbps,
  })), [history]);

  const phase: VizPhase = !connected ? "offline" : state?.status === "loading" || state?.status === "unloading" ? "loading"
    : state?.status === "error" ? "error" : state?.active ? "generating" : state?.status === "ready" ? "idle" : "offline";

  const tempTone = (g?.temp_c ?? 0) >= 83 ? "red" : (g?.temp_c ?? 0) >= 75 ? "amber" : "green";

  return (
    <div className="space-y-4">
      {/* the model, as the system sees it right now */}
      <Card className="relative overflow-hidden">
        <div className="absolute inset-y-0 right-0 w-1/2 opacity-70 [mask-image:linear-gradient(to_left,black_40%,transparent)]">
          <NeuralViz phase={phase} layers={model?.viz.layers} experts={model?.viz.experts ?? 0} active={model?.viz.active_experts} activity={(g?.util ?? 0) / 100} density="compact" className="h-full w-full" />
        </div>
        <div className="relative p-5">
          <div className="flex items-center gap-2 text-xs text-muted"><StatusDot tone={d.tone} pulse={d.busy} /> Current model</div>
          <div className="mt-2 text-xl font-semibold tracking-tight">{model?.name ?? "Nothing loaded"}</div>
          <div className="mt-1 text-sm text-muted">{d.label}{state?.error ? ` · ${state.error}` : ""}</div>
          <div className="mt-4 flex flex-wrap gap-x-8 gap-y-2 text-xs">
            <KV k="VRAM used by model" v={fmtGb(state?.vram_model_gb)} />
            <KV k="Loaded" v={state?.loaded_at ? `${fmtDuration(Date.now() / 1000 - state.loaded_at)} ago` : "—"} />
            <KV k="Idle for" v={state?.idle_s != null ? fmtDuration(state.idle_s) : "—"} />
            <KV k="Worker process" v={system?.worker ? `pid ${system.worker.pid} · ${fmtGb(system.worker.rss_gb)} RAM · ${system.worker.threads} threads` : "—"} />
            <KV k="Waiting requests" v={String(state?.queued ?? 0)} />
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat icon={Zap} label={g?.name ?? "GPU"} value={`${fmtNum(g?.util)}%`} sub={`${fmtNum(g?.clock_mhz)} MHz · memory ${fmtNum(g?.mem_util)}%`}>
          <Meter value={g?.util} max={100} />
        </Stat>
        <Stat icon={MemoryStick} label="VRAM" value={fmtGb(g?.vram_used_gb)} sub={`of ${fmtGb(g?.vram_total_gb)}`}>
          <Meter value={g?.vram_used_gb} max={g?.vram_total_gb} tone="violet" />
        </Stat>
        <Stat icon={Cpu} label={`CPU · ${system?.cpu_count ?? "—"} threads`} value={`${fmtNum(system?.cpu)}%`} sub={`load ${system?.load.map((l) => l.toFixed(1)).join(" ") ?? "—"}`}>
          <div className="flex h-6 items-end gap-px">
            {(system?.cpu_cores ?? []).map((c, i) => (
              <div key={i} className="flex-1 rounded-[1px] bg-cyan/70 transition-[height] duration-700" style={{ height: `${Math.max(4, c)}%` }} />
            ))}
          </div>
        </Stat>
        <Stat icon={MemoryStick} label="RAM (WSL)" value={fmtGb(system?.ram_used_gb)} sub={`of ${fmtGb(system?.ram_total_gb)} · ${fmtGb(system?.ram_cache_gb)} cache`}>
          <Meter value={system?.ram_used_gb} max={system?.ram_total_gb} tone="amber" />
        </Stat>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="GPU utilisation" series={[S.gpu]}>
          <LiveChart data={data} series={[S.gpu]} domain={[0, 100]} />
        </ChartCard>
        <ChartCard title="VRAM" series={[S.vram]} right={g?.vram_total_gb ? <span className="text-[11px] text-subtle">max {fmtGb(g.vram_total_gb, 0)}</span> : null}>
          <LiveChart data={data} series={[S.vram]} domain={[0, Math.ceil(g?.vram_total_gb ?? 12)]} />
        </ChartCard>
        <ChartCard title="CPU" series={[S.cpu]}>
          <LiveChart data={data} series={[S.cpu]} domain={[0, 100]} />
        </ChartCard>
        <ChartCard title="Memory" series={[S.ram]}>
          <LiveChart data={data} series={[S.ram]} domain={[0, Math.ceil(system?.ram_total_gb ?? 26)]} />
        </ChartCard>
        <ChartCard title="GPU temperature" series={[S.temp]} right={<Badge tone={tempTone}>{fmtNum(g?.temp_c)}°C</Badge>}>
          <LiveChart data={data} series={[S.temp]} domain={[20, 95]} />
        </ChartCard>
        <ChartCard title="GPU power" series={[S.power]} right={g?.power_limit_w ? <span className="text-[11px] text-subtle">limit {fmtNum(g.power_limit_w)} W</span> : null}>
          <LiveChart data={data} series={[S.power]} domain={[0, Math.ceil(g?.power_limit_w ?? 170)]} />
        </ChartCard>
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat icon={Timer} label="Uptime" value={fmtDuration(system?.uptime_s)} sub="since WSL started" />
        <Stat icon={Thermometer} label="GPU fan" value={g?.fan != null ? `${g.fan}%` : "—"} sub={`${fmtNum(g?.power_w)} W draw`} />
        <Stat icon={HardDrive} label="Disk" value={fmtGb(system?.disk_used_gb, 0)} sub={`of ${fmtGb(system?.disk_total_gb, 0)}`}>
          <Meter value={system?.disk_used_gb} max={system?.disk_total_gb} tone="green" />
        </Stat>
        <Stat icon={Network} label="Network" value={`${fmtNum(system?.net_rx_mbps, 1)}`} sub={`Mb/s down · ${fmtNum(system?.net_tx_mbps, 1)} up`} />
      </div>
      <ChartCard title="Network" series={[S.rx, S.tx]}>
        <LiveChart data={data} series={[S.rx, S.tx]} height={140} />
      </ChartCard>
    </div>
  );
}

function KV({ k, v }: { k: string; v: string }) {
  return (
    <div>
      <div className="text-subtle">{k}</div>
      <div className="mt-0.5 font-mono text-foreground">{v}</div>
    </div>
  );
}
