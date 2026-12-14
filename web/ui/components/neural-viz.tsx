"use client";

// A picture of a mixture-of-experts transformer at work, drawn the way the model actually runs:
//
//   token ──► attention ──► router ◆──► 8 of 256 experts ──► ⊕ ──► next layer … ──► out
//
// Each layer's experts are a grid of cells. For every streamed token the router picks 8 of
// them (weighted, with slowly drifting preferences, so some experts end up "specialising" and
// keep a faint heat trace), the signal fans out to just those cells and back into the residual
// stream. A dense model (experts = 0) shows one feed-forward block per layer that lights up
// whole. Only a few of the real layers fit on screen: the gap stands for the rest.
// It's an illustration of what's happening, not a readout of the real activations.
import { useEffect, useImperativeHandle, useRef } from "react";

export type VizPhase = "offline" | "idle" | "loading" | "thinking" | "generating" | "error";

export interface NeuralVizHandle {
  pulse: (kind?: "content" | "reasoning") => void;
}

interface Props {
  phase: VizPhase;
  layers?: number;         // the model's real layer count
  experts?: number;        // experts per layer; 0 for a dense model
  active?: number;         // experts the router picks per token
  activity?: number;       // 0..1, e.g. GPU utilisation
  className?: string;
  density?: "full" | "compact";
  ref?: React.Ref<NeuralVizHandle>;
}

type RGB = [number, number, number];
const PALETTE: Record<VizPhase, RGB> = {
  offline: [120, 120, 132],
  idle: [50, 145, 255],
  loading: [245, 165, 36],
  thinking: [150, 110, 250],
  generating: [80, 227, 194],
  error: [229, 72, 77],
};
const REASONING: RGB = [150, 110, 250];
const CONTENT: RGB = [80, 227, 194];
const BASE: RGB = [64, 64, 74];
// tokens drawn in flight at once (real ones arrive at ~35 a second); the thin strip shows fewer
const MAX_TOKENS = { full: 36, compact: 14 };

interface Block {
  layer: number;          // the real layer number shown (1-based)
  attnX: number; routerX: number; gx: number; gy: number; combineX: number;
  heat: Float32Array;     // how lit each expert is right now
  usage: Float32Array;    // how often each expert has been picked lately
  weights: Float32Array;  // the router's current preferences
  attnFlash: number; routerFlash: number; combineFlash: number;
}
interface Token { color: RGB; alpha: number; block: number; stage: "travel" | "route" | "exit"; t: number; x0: number; chosen: number[]; lit: boolean }
interface Link { block: number; cell: number; born: number; color: RGB }
interface Gap { x0: number; x1: number; hidden: number }

const rgba = ([r, g, b]: RGB, a: number) => `rgba(${r},${g},${b},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t].map(Math.round) as RGB;

function gauss() {
  return Math.sqrt(-2 * Math.log(Math.random() + 1e-9)) * Math.cos(2 * Math.PI * Math.random());
}

/** k distinct indexes, picked in proportion to weight (Efraimidis–Spirakis). */
function pick(weights: Float32Array, k: number): number[] {
  const keys: [number, number][] = [];
  for (let i = 0; i < weights.length; i++) keys.push([Math.pow(Math.random(), 1 / weights[i]), i]);
  keys.sort((a, b) => b[0] - a[0]);
  return keys.slice(0, k).map(([, i]) => i);
}

function bez(x0: number, y0: number, cx: number, cy: number, x1: number, y1: number, u: number): [number, number] {
  const v = 1 - u;
  return [v * v * x0 + 2 * v * u * cx + u * u * x1, v * v * y0 + 2 * v * u * cy + u * u * y1];
}

export function NeuralViz({ phase, layers = 40, experts = 0, active = 8, activity = 0, className, density = "full", ref }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const phaseRef = useRef(phase);
  const activityRef = useRef(activity);
  const pulses = useRef<("content" | "reasoning")[]>([]);
  useEffect(() => {
    phaseRef.current = phase;
    activityRef.current = activity;
  }, [phase, activity]);

  useImperativeHandle(ref, () => ({
    pulse: (kind = "content") => { if (pulses.current.length < 64) pulses.current.push(kind); },
  }), []);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const compact = density === "compact";
    const moe = experts > 0;
    const E = moe ? experts : 64;                  // a dense layer is drawn as one 64-cell block
    const K = moe ? Math.min(active, E) : E;
    const rows = compact ? Math.max(4, Math.round(Math.sqrt(E / 4))) : Math.ceil(Math.sqrt(E));
    const cols = Math.ceil(E / rows);

    let w = 0, h = 0, dpr = 1, raf = 0, last = performance.now(), time = 0;
    let pitch = 6, sy = 0, inX = 0, outX = 0;
    let gap: Gap | null = null;
    let blocks: Block[] = [];
    const tokens: Token[] = [];
    let links: Link[] = [];
    let lastPulse = -10, spawnAcc = 0, driftAcc = 0, inFlash = 0;

    const newBlock = (layer: number): Block => {
      const weights = new Float32Array(E);
      for (let i = 0; i < E; i++) weights[i] = Math.exp(gauss() * 0.9);
      return { layer, attnX: 0, routerX: 0, gx: 0, gy: 0, combineX: 0, heat: new Float32Array(E),
        usage: new Float32Array(E), weights, attnFlash: 0, routerFlash: 0, combineFlash: 0 };
    };

    const layout = () => {
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      const rect = canvas.getBoundingClientRect();
      w = rect.width; h = rect.height;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));

      // how many layers fit at a comfortable cell size; always the first ones and the last one
      const unit = cols + 9;                                     // one layer, in pitches
      const target = Math.min((h * (compact ? 0.62 : 0.56)) / rows, compact ? 7 : 9);
      const avail = w * 0.94;
      let n = Math.max(2, Math.min(6, layers, Math.floor(avail / (unit * target))));
      const span = () => n * unit + (layers > n ? 7 : 0) + 4;
      pitch = Math.min(target, avail / span());
      while (n > 2 && pitch < (compact ? 3 : 4.5)) { n--; pitch = Math.min(target, avail / span()); }

      const shown = layers > n
        ? [...Array.from({ length: n - 1 }, (_, i) => i + 1), layers]
        : Array.from({ length: n }, (_, i) => i + 1);
      // keep each layer's router preferences and heat across resizes
      const byLayer = new Map(blocks.map((b) => [b.layer, b]));
      blocks = shown.map((l) => byLayer.get(l) ?? newBlock(l));
      tokens.length = 0;
      links = [];

      sy = h / 2;
      let x = (w - span() * pitch) / 2;
      inX = x + pitch;
      x += 2 * pitch;
      gap = null;
      blocks.forEach((b, i) => {
        if (layers > n && i === blocks.length - 1) {
          gap = { x0: x, x1: x + 7 * pitch, hidden: layers - n };
          x += 7 * pitch;
        }
        b.attnX = x + 1.1 * pitch;
        b.routerX = x + 3.3 * pitch;
        b.gx = x + 4.6 * pitch;
        b.gy = sy - (rows * pitch) / 2;
        b.combineX = b.gx + (cols + 1.6) * pitch;
        x += unit * pitch;
      });
      outX = x + pitch;
    };
    const ro = new ResizeObserver(layout);
    ro.observe(canvas);
    layout();

    const cell = (b: Block, i: number): [number, number] =>
      [b.gx + ((i % cols) + 0.5) * pitch, b.gy + (Math.floor(i / cols) + 0.5) * pitch];

    const spawn = (color: RGB, alpha: number) => {
      inFlash = 1;
      if (tokens.length >= MAX_TOKENS[density] || !blocks.length) return;
      tokens.push({ color, alpha, block: 0, stage: "travel", t: 0, x0: inX, chosen: [], lit: false });
    };

    const label = (text: string, x: number, y: number) => {
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = "rgba(161,161,161,0.45)";
      ctx.fillText(text, x, y);
    };

    const frame = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000) * (reduced ? 0.4 : 1);
      last = now;
      time += dt;
      const ph = phaseRef.current;
      const act = Math.max(0, Math.min(1, activityRef.current));
      const tint = PALETTE[ph];
      const busy = ph === "thinking" || ph === "generating";

      // ---- new tokens: real ones from pulse(), else a gentle ambient flow ----
      while (pulses.current.length) {
        const kind = pulses.current.shift()!;
        lastPulse = time;
        spawn(kind === "reasoning" ? REASONING : CONTENT, 1);
      }
      const ambient = time - lastPulse < 1 ? 0 : busy ? 6 + act * 10 : ph === "idle" ? 0.5 : ph === "error" ? 0.15 : 0;
      spawnAcc += ambient * dt;
      while (spawnAcc >= 1) {
        spawnAcc -= 1;
        spawn(busy ? (ph === "thinking" ? REASONING : CONTENT) : tint, busy ? 0.85 : 0.5);
      }

      // the router's preferences drift slowly, as they do from topic to topic
      driftAcc += dt;
      if (driftAcc > 0.5) {
        driftAcc = 0;
        for (const b of blocks) for (let n = 0; n < E * 0.04; n++) {
          const i = Math.floor(Math.random() * E);
          b.weights[i] = Math.min(20, Math.max(0.05, b.weights[i] * Math.exp(gauss() * 0.5)));
        }
      }

      // ---- move tokens ----
      const speed = Math.max(420, w * 0.9);       // px/s along the residual stream
      const routeTime = 0.32;
      for (let i = tokens.length - 1; i >= 0; i--) {
        const tk = tokens[i];
        if (tk.stage === "travel") {
          const b = blocks[tk.block];
          const before = tk.x0 + (b.routerX - tk.x0) * tk.t;
          tk.t += (dt * speed) / Math.max(1, b.routerX - tk.x0);
          const after = tk.x0 + (b.routerX - tk.x0) * Math.min(1, tk.t);
          if (before < b.attnX && after >= b.attnX) b.attnFlash = 1;
          if (tk.t >= 1) {
            tk.stage = "route"; tk.t = 0; tk.lit = false;
            tk.chosen = moe ? pick(b.weights, K) : [];
            b.routerFlash = 1;
          }
        } else if (tk.stage === "route") {
          const b = blocks[tk.block];
          tk.t += dt / routeTime;
          if (!tk.lit && tk.t >= 0.5) {   // the signal reaches the experts
            tk.lit = true;
            if (moe) {
              for (const c of tk.chosen) {
                b.heat[c] = 1;
                b.usage[c] = Math.min(1, b.usage[c] + 0.08);
                b.weights[c] = Math.min(20, b.weights[c] * 1.015);   // used experts get a little likelier
                if (!compact) links.push({ block: tk.block, cell: c, born: time, color: tk.color });
              }
            } else {
              for (let c = 0; c < E; c++) b.heat[c] = Math.max(b.heat[c], 0.55 + Math.random() * 0.35);
            }
          }
          if (tk.t >= 1) {
            b.combineFlash = 1;
            tk.x0 = b.combineX;
            tk.t = 0;
            if (tk.block === blocks.length - 1) tk.stage = "exit";
            else { tk.block++; tk.stage = "travel"; }
          }
        } else {
          tk.t += (dt * speed) / Math.max(1, outX - tk.x0);
          if (tk.t >= 1) tokens.splice(i, 1);
        }
      }

      // ---- fade ----
      const heatFade = Math.exp(-dt * (busy ? 2.4 : 1.6)), useFade = Math.exp(-dt / 45);
      for (const b of blocks) {
        for (let i = 0; i < E; i++) { b.heat[i] *= heatFade; b.usage[i] *= useFade; }
        b.attnFlash *= Math.exp(-dt * 6); b.routerFlash *= Math.exp(-dt * 6); b.combineFlash *= Math.exp(-dt * 6);
      }
      inFlash *= Math.exp(-dt * 5);
      links = links.filter((l) => time - l.born < 0.7);
      // loading: the weights fill each layer in turn
      if (ph === "loading") {
        const t = (time * 0.7) % (blocks.length + 0.6);
        blocks.forEach((b, bi) => {
          const filled = Math.max(0, Math.min(1, t - bi)) * E;
          for (let i = 0; i < E; i++) if (i < filled && i > filled - E * 0.25) b.heat[i] = Math.max(b.heat[i], 0.7);
        });
      }

      // ---- draw ----
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const dim = ph === "offline" ? 0.5 : 1;

      // residual stream
      ctx.lineWidth = 1;
      ctx.strokeStyle = rgba(tint, 0.16 * dim);
      const g = gap as Gap | null;
      ctx.beginPath();
      if (g) {
        ctx.moveTo(inX, sy); ctx.lineTo(g.x0, sy);
        ctx.moveTo(g.x1, sy); ctx.lineTo(outX, sy);
        ctx.stroke();
        ctx.setLineDash([2, 4]);
        ctx.beginPath(); ctx.moveTo(g.x0, sy); ctx.lineTo(g.x1, sy); ctx.stroke();
        ctx.setLineDash([]);
        const mid = (g.x0 + g.x1) / 2;
        ctx.fillStyle = rgba(tint, 0.4 * dim);
        for (const dx of [-pitch * 1.2, 0, pitch * 1.2]) { ctx.beginPath(); ctx.arc(mid + dx, sy - pitch * 1.4, 1.2, 0, Math.PI * 2); ctx.fill(); }
        if (!compact) label(`+${g.hidden} layers`, mid, sy + pitch * 2.6);
      } else {
        ctx.moveTo(inX, sy); ctx.lineTo(outX, sy); ctx.stroke();
      }

      // input and output
      for (const [x, f] of [[inX, inFlash], [outX, 0]] as const) {
        ctx.fillStyle = rgba(tint, (0.35 + f * 0.6) * dim);
        ctx.beginPath(); ctx.arc(x, sy, Math.max(2, pitch * 0.35), 0, Math.PI * 2); ctx.fill();
      }

      const s = Math.max(1.5, pitch * 0.62);
      const node = (x: number, flash: number, shape: "ring" | "diamond" | "plus") => {
        const r = Math.max(2.2, pitch * 0.55) * (1 + flash * 0.35);
        ctx.strokeStyle = rgba(tint, (0.4 + flash * 0.6) * dim);
        ctx.fillStyle = "#000";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        if (shape === "diamond") { ctx.moveTo(x, sy - r * 1.2); ctx.lineTo(x + r * 1.2, sy); ctx.lineTo(x, sy + r * 1.2); ctx.lineTo(x - r * 1.2, sy); ctx.closePath(); }
        else ctx.arc(x, sy, r, 0, Math.PI * 2);
        ctx.fill(); ctx.stroke();
        if (shape === "plus") {
          ctx.beginPath(); ctx.moveTo(x - r * 0.55, sy); ctx.lineTo(x + r * 0.55, sy); ctx.moveTo(x, sy - r * 0.55); ctx.lineTo(x, sy + r * 0.55); ctx.stroke();
        }
        if (flash > 0.05) {
          ctx.fillStyle = rgba(tint, flash * 0.25);
          ctx.beginPath(); ctx.arc(x, sy, r * 3, 0, Math.PI * 2); ctx.fill();
        }
      };
      for (const b of blocks) {
        // the expert grid
        ctx.strokeStyle = rgba(tint, 0.12 * dim);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(b.gx - pitch * 0.5, b.gy - pitch * 0.5, (cols + 1) * pitch, (rows + 1) * pitch, pitch * 0.8);
        ctx.stroke();
        for (let i = 0; i < E; i++) {
          const [cx, cy] = cell(b, i);
          const heat = b.heat[i], use = b.usage[i];
          const c = mix(BASE, tint, Math.min(1, heat + use * 0.5));
          ctx.fillStyle = rgba(c, ph === "offline" ? 0.3 : 0.38 + use * 0.4 + heat * 0.7);
          ctx.fillRect(cx - s / 2, cy - s / 2, s, s);
        }
        node(b.attnX, b.attnFlash, "ring");
        if (moe) node(b.routerX, b.routerFlash, "diamond");
        node(b.combineX, b.combineFlash, "plus");
        if (!compact) label(`Layer ${b.layer}`, b.gx + (cols * pitch) / 2, b.gy + (rows + 2.2) * pitch);
      }
      if (!compact && blocks.length) {
        const b = blocks[0];
        label(moe ? "attention · router · experts · ⊕" : "attention · feed-forward · ⊕",
          (b.attnX + b.combineX) / 2, b.gy - pitch * 1.6);
      }

      ctx.globalCompositeOperation = "lighter";
      // routing links: router -> chosen expert -> combine, fading out
      ctx.lineWidth = 1;
      for (const l of links) {
        const b = blocks[l.block];
        if (!b) continue;
        const a = 0.42 * Math.exp(-(time - l.born) * 4);
        const [cx, cy] = cell(b, l.cell);
        ctx.strokeStyle = rgba(l.color, a);
        ctx.beginPath();
        ctx.moveTo(b.routerX, sy);
        ctx.quadraticCurveTo(b.routerX + (cx - b.routerX) * 0.25, cy, cx, cy);
        ctx.quadraticCurveTo(b.combineX - (b.combineX - cx) * 0.25, cy, b.combineX, sy);
        ctx.stroke();
      }
      // glow on lit experts
      for (const b of blocks) for (let i = 0; i < E; i++) {
        if (b.heat[i] < 0.25) continue;
        const [cx, cy] = cell(b, i);
        ctx.fillStyle = rgba(tint, b.heat[i] * 0.22);
        ctx.fillRect(cx - s * 1.3, cy - s * 1.3, s * 2.6, s * 2.6);
      }
      // tokens
      const dot = (color: RGB, x: number, y: number, r: number, a: number) => {
        ctx.fillStyle = rgba(color, a * 0.25);
        ctx.beginPath(); ctx.arc(x, y, r * 3, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = rgba(color, a);
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
      };
      for (const tk of tokens) {
        if (tk.stage === "travel" || tk.stage === "exit") {
          const target = tk.stage === "travel" ? blocks[tk.block].routerX : outX;
          const x = tk.x0 + (target - tk.x0) * Math.min(1, tk.t);
          const grad = ctx.createLinearGradient(x - 18, sy, x, sy);
          grad.addColorStop(0, rgba(tk.color, 0));
          grad.addColorStop(1, rgba(tk.color, 0.7 * tk.alpha));
          ctx.strokeStyle = grad;
          ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.moveTo(x - 18, sy); ctx.lineTo(x, sy); ctx.stroke();
          dot(tk.color, x, sy, 1.8, tk.alpha);
        } else {
          const b = blocks[tk.block];
          const u = Math.min(1, tk.t);
          if (moe) {
            for (const c of tk.chosen) {
              const [cx, cy] = cell(b, c);
              const [x, y] = u < 0.5
                ? bez(b.routerX, sy, b.routerX + (cx - b.routerX) * 0.25, cy, cx, cy, u / 0.5)
                : bez(cx, cy, b.combineX - (b.combineX - cx) * 0.25, cy, b.combineX, sy, (u - 0.5) / 0.5);
              dot(tk.color, x, y, compact ? 1 : 1.3, tk.alpha * (compact ? 0.7 : 0.9));
            }
          } else {
            dot(tk.color, b.routerX + (b.combineX - b.routerX) * u, sy, 1.8, tk.alpha);
          }
        }
      }
      ctx.globalCompositeOperation = "source-over";
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [experts, active, layers, density]);

  return <canvas ref={canvasRef} className={className} aria-hidden="true" />;
}
