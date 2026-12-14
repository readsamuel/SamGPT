"use client";

// A living picture of the model at work: a slowly turning 3D network of layers, with signals
// travelling through it. Each streamed token fires a burst; for mixture-of-experts models a
// few "expert" nodes in the middle layers light up per token, as only 8 of 256 really do.
// It's an illustration of what's happening, not a readout of the real activations.
import { useEffect, useImperativeHandle, useRef } from "react";

export type VizPhase = "offline" | "idle" | "loading" | "thinking" | "generating" | "error";

export interface NeuralVizHandle {
  pulse: (kind?: "content" | "reasoning") => void;
}

interface Props {
  phase: VizPhase;
  layers?: number;         // the model's real layer count (shown as a smaller number of columns)
  experts?: number;        // 0 for dense models
  active?: number;         // experts picked per token (accepted for compatibility; not drawn)
  activity?: number;       // 0..1, e.g. GPU utilisation
  className?: string;
  density?: "full" | "compact";
  ref?: React.Ref<NeuralVizHandle>;
}

interface Node { x: number; y: number; z: number; col: number; expert: boolean; energy: number; out: number[]; px: number; py: number; s: number }
interface Edge { a: number; b: number }
interface Signal { e: number; t: number; v: number; hue: number }

const COLORS: Record<VizPhase, [number, number, number][]> = {
  offline: [[130, 130, 140]],
  idle: [[50, 145, 255], [80, 120, 255]],
  loading: [[245, 165, 36], [255, 200, 90]],
  thinking: [[139, 92, 246], [168, 132, 255], [110, 90, 255]],
  generating: [[80, 227, 194], [50, 145, 255], [139, 92, 246]],
  error: [[229, 72, 77]],
};

function rand(seed: number) {
  return () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
}

function build(experts: number, compact: boolean) {
  const r = rand(7 + experts);
  const moe = experts > 0;
  // column sizes: input, hidden..., output; expert banks in the middle for MoE models
  const cols = compact
    ? (moe ? [5, 7, 16, 16, 16, 7, 5] : [5, 8, 10, 10, 8, 5])
    : (moe ? [6, 9, 22, 22, 22, 22, 9, 6] : [6, 10, 13, 14, 13, 10, 6]);
  const nodes: Node[] = [];
  const colStart: number[] = [];
  cols.forEach((n, c) => {
    colStart.push(nodes.length);
    const expert = moe && n >= 16;
    for (let i = 0; i < n; i++) {
      const y = n === 1 ? 0 : (i / (n - 1)) * 2 - 1;
      nodes.push({
        x: (c / (cols.length - 1)) * 2 - 1,
        y: y * (expert ? 0.95 : 0.78) + (r() - 0.5) * 0.06,
        z: (r() - 0.5) * (expert ? 0.9 : 0.6),
        col: c, expert, energy: 0, out: [], px: 0, py: 0, s: 1,
      });
    }
  });
  const edges: Edge[] = [];
  for (let c = 0; c < cols.length - 1; c++) {
    for (let i = 0; i < cols[c]; i++) {
      const a = colStart[c] + i;
      const fan = Math.min(cols[c + 1], nodes[a].expert || cols[c + 1] >= 16 ? 4 : 3);
      const used = new Set<number>();
      // mostly connect to nearby nodes, plus the odd long connection
      const centre = (i / Math.max(1, cols[c] - 1)) * (cols[c + 1] - 1);
      for (let k = 0; k < fan; k++) {
        let j = Math.round(centre + (r() - 0.5) * (k === 0 ? 2 : cols[c + 1] * 0.7));
        j = Math.max(0, Math.min(cols[c + 1] - 1, j));
        if (used.has(j)) continue;
        used.add(j);
        nodes[a].out.push(edges.length);
        edges.push({ a, b: colStart[c + 1] + j });
      }
    }
  }
  return { nodes, edges, cols, colStart };
}

export function NeuralViz({ phase, experts = 0, activity = 0, className, density = "full", ref }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const phaseRef = useRef(phase);
  const activityRef = useRef(activity);
  const pulses = useRef<("content" | "reasoning")[]>([]);
  useEffect(() => {
    phaseRef.current = phase;
    activityRef.current = activity;
  }, [phase, activity]);

  useImperativeHandle(ref, () => ({
    pulse: (kind = "content") => { if (pulses.current.length < 12) pulses.current.push(kind); },
  }), []);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const net = build(experts, density === "compact");
    const { nodes, edges, cols, colStart } = net;
    const signals: Signal[] = [];
    let w = 0, h = 0, dpr = 1, raf = 0, last = performance.now(), time = 0;
    let activeExperts = new Set<number>();
    let spawnAcc = 0;

    const resize = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      w = rect.width; h = rect.height;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
    };
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();

    const pickExperts = () => {
      activeExperts = new Set();
      for (let c = 0; c < cols.length; c++) {
        if (!nodes[colStart[c]].expert) continue;
        const k = Math.max(2, Math.round(cols[c] * 0.12));
        for (let i = 0; i < k; i++) activeExperts.add(colStart[c] + Math.floor(Math.random() * cols[c]));
      }
    };

    const fire = (from: number, hue: number, speed = 1) => {
      const n = nodes[from];
      n.energy = Math.min(1.4, n.energy + 0.8);
      let outs = n.out;
      // into an expert bank: route only to the currently active experts, like a router would
      if (activeExperts.size && outs.some((e) => nodes[edges[e].b].expert)) {
        const routed = outs.filter((e) => activeExperts.has(edges[e].b));
        outs = routed.length ? routed : [outs[Math.floor(Math.random() * outs.length)]];
      }
      for (const e of outs) {
        if (signals.length > 420) break;
        if (Math.random() < 0.72) signals.push({ e, t: 0, v: (0.9 + Math.random() * 0.6) * speed, hue });
      }
    };

    const burst = (strength: number, hue: number) => {
      pickExperts();
      const n0 = cols[0];
      for (let i = 0; i < strength; i++) fire(colStart[0] + Math.floor(Math.random() * n0), hue, 1.25);
    };

    const frame = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000) * (reduced ? 0.4 : 1);
      last = now;
      time += dt;
      const ph = phaseRef.current;
      const act = Math.max(0, Math.min(1, activityRef.current));
      const palette = COLORS[ph];

      // ---- spawn ----
      while (pulses.current.length) {
        const kind = pulses.current.shift()!;
        burst(kind === "reasoning" ? 2 : 3, kind === "reasoning" ? 0 : Math.floor(Math.random() * palette.length));
      }
      const rate = { offline: 0, idle: 0.9, loading: 0, thinking: 7, generating: 4, error: 0.3 }[ph] * (1 + act * 1.5);
      spawnAcc += rate * dt;
      while (spawnAcc >= 1) {
        spawnAcc -= 1;
        if (ph === "thinking" && Math.random() < 0.15) pickExperts();
        fire(colStart[0] + Math.floor(Math.random() * cols[0]), Math.floor(Math.random() * palette.length));
      }

      // ---- project (slow turn around the vertical axis) ----
      const ang = Math.sin(time * 0.12) * 0.42 + (ph === "offline" ? 0 : 0.0);
      const tilt = Math.sin(time * 0.07) * 0.12;
      const cosA = Math.cos(ang), sinA = Math.sin(ang), cosT = Math.cos(tilt), sinT = Math.sin(tilt);
      const spanX = w * 0.42, spanY = h * 0.36, f = 2.4;
      for (const n of nodes) {
        const x = n.x * cosA + n.z * sinA;
        let z = -n.x * sinA + n.z * cosA;
        const y = n.y * cosT - z * sinT;
        z = n.y * sinT + z * cosT;
        const s = f / (f + z);
        n.px = w / 2 + x * spanX * s;
        n.py = h / 2 + y * spanY * s;
        n.s = s;
        // loading: a wave sweeps across the layers
        if (ph === "loading") {
          const wave = Math.max(0, Math.sin(time * 2.2 - (n.col / cols.length) * 5));
          n.energy = Math.max(n.energy, wave ** 6 * 0.9);
        }
        n.energy *= Math.pow(ph === "offline" ? 0.5 : 0.08, dt);
      }

      // ---- draw ----
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const [br, bg, bb] = palette[0];

      // edges
      ctx.lineWidth = 0.6;
      for (const e of edges) {
        const a = nodes[e.a], b = nodes[e.b];
        const glow = Math.max(a.energy, b.energy);
        const depth = (a.s + b.s) / 2;
        const alpha = (0.075 + glow * 0.3) * (depth - 0.35);
        if (alpha <= 0.004) continue;
        ctx.strokeStyle = `rgba(${br},${bg},${bb},${alpha.toFixed(3)})`;
        ctx.beginPath();
        ctx.moveTo(a.px, a.py);
        ctx.lineTo(b.px, b.py);
        ctx.stroke();
      }

      ctx.globalCompositeOperation = "lighter";
      // signals
      for (let i = signals.length - 1; i >= 0; i--) {
        const sg = signals[i];
        sg.t += dt * sg.v * 1.6;
        const e = edges[sg.e];
        if (sg.t >= 1) {
          signals.splice(i, 1);
          const nb = nodes[e.b];
          if (nb.out.length) fire(e.b, sg.hue);
          else nb.energy = Math.min(1.4, nb.energy + 0.9);
          continue;
        }
        const a = nodes[e.a], b = nodes[e.b];
        const x = a.px + (b.px - a.px) * sg.t, y = a.py + (b.py - a.py) * sg.t;
        const [r, g, bl] = palette[sg.hue % palette.length];
        const tx = a.px + (b.px - a.px) * Math.max(0, sg.t - 0.12), ty = a.py + (b.py - a.py) * Math.max(0, sg.t - 0.12);
        const grad = ctx.createLinearGradient(tx, ty, x, y);
        grad.addColorStop(0, `rgba(${r},${g},${bl},0)`);
        grad.addColorStop(1, `rgba(${r},${g},${bl},0.85)`);
        ctx.strokeStyle = grad;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(tx, ty);
        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.fillStyle = `rgba(${r},${g},${bl},0.95)`;
        ctx.beginPath();
        ctx.arc(x, y, 1.3, 0, Math.PI * 2);
        ctx.fill();
      }

      // nodes
      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        const routed = activeExperts.has(i) && (ph === "generating" || ph === "thinking");
        const e = Math.min(1, n.energy + (routed ? 0.25 : 0));
        const base = (n.expert ? 1.1 : 1.6) * n.s;
        const [r, g, bl] = palette[i % palette.length];
        if (e > 0.05) {
          const rad = base * (4 + e * 7);
          const glow = ctx.createRadialGradient(n.px, n.py, 0, n.px, n.py, rad);
          glow.addColorStop(0, `rgba(${r},${g},${bl},${(0.55 * e).toFixed(3)})`);
          glow.addColorStop(1, `rgba(${r},${g},${bl},0)`);
          ctx.fillStyle = glow;
          ctx.beginPath();
          ctx.arc(n.px, n.py, rad, 0, Math.PI * 2);
          ctx.fill();
        }
        const lum = 0.38 + e * 0.7;
        ctx.fillStyle = ph === "offline"
          ? `rgba(150,150,160,${(0.55 * (n.s - 0.3)).toFixed(3)})`
          : `rgba(${Math.round(r * 0.6 + 100 * e)},${Math.round(g * 0.6 + 100 * e)},${Math.round(bl * 0.6 + 100 * e)},${Math.min(1, lum * (n.s - 0.1)).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(n.px, n.py, base * (1 + e * 0.6), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalCompositeOperation = "source-over";
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [experts, density]);

  return <canvas ref={canvasRef} className={className} aria-hidden="true" />;
}
