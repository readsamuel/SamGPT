"use client";

// The roundtable as a living network, in the same style as the main page's: every persona is a
// small turning cluster of neurons in its own colour, seated round a shared "task core". The
// speaker's cluster fires with every token it writes and feeds the core; a handoff sends a glowing
// packet along an arc to the next persona, which lights up as it lands. Personas can be dragged on,
// round and off the table. Like the main animation, it illustrates what's going on, not real activations.
import { Maximize2, Minus, Plus, X } from "lucide-react";
import { useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import type { Persona } from "@/lib/api";
import { cn } from "@/lib/utils";
import { iconFor, rgb } from "./personas";

export type TablePhase = "offline" | "idle" | "loading" | "running";

export interface TableVizHandle {
  pulse: (id: string, kind?: "content" | "reasoning") => void;
  send: (from: string, to: string) => void;   // persona ids, or "core" / "user"
  finale: (id: string) => void;
}

interface Props {
  seats: Persona[];
  speaking: string | null;
  phase: TablePhase;
  editable: boolean;
  onDropPersona: (id: string, index: number) => void;
  onRemove: (id: string) => void;
  onEdit: (p: Persona) => void;
  className?: string;
  ref?: React.Ref<TableVizHandle>;
}

type RGB = [number, number, number];
interface N { x: number; y: number; z: number; energy: number; px: number; py: number; s: number; c: RGB }
interface Cluster {
  id: string; color: RGB; nodes: N[]; edges: [number, number][]; out: number[][];
  angle: number; scale: number; leaving: boolean; seed: number;
  cx: number; cy: number; depth: number; r: number; links: number[];
}
interface EdgeSig { cl: Cluster; e: number; t: number; v: number }
interface Packet { from: string; to: string; t: number; delay: number; dur: number; a: RGB; b: RGB; small: boolean }
interface Spark { x: number; y: number; vx: number; vy: number; life: number; c: RGB }
interface Wave { x: number; y: number; r: number; max: number; life: number; c: RGB }

const CORE_COLORS: RGB[] = [[80, 227, 194], [50, 145, 255], [139, 92, 246]];
const USER: RGB = [237, 237, 237];
export const PERSONA_MIME = "application/x-persona";

function makeCluster(id: string, color: RGB, count: number, seed: number, palette?: RGB[]): Cluster {
  let s = seed * 9301 + 49297;
  const r = () => ((s = (s * 16807) % 2147483647) - 1) / 2147483646;
  const nodes: N[] = [{ x: 0, y: 0, z: 0, energy: 0, px: 0, py: 0, s: 1, c: color }];
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < count; i++) {
    const y = 1 - (i / (count - 1)) * 2;
    const rad = Math.sqrt(1 - y * y);
    const th = golden * i + r() * 0.6;
    const k = 0.75 + r() * 0.3;
    nodes.push({ x: Math.cos(th) * rad * k, y: y * k, z: Math.sin(th) * rad * k, energy: 0, px: 0, py: 0, s: 1,
      c: palette ? palette[i % palette.length] : color });
  }
  const edges: [number, number][] = [];
  const out: number[][] = nodes.map(() => []);
  const add = (a: number, b: number) => { out[a].push(edges.length); edges.push([a, b]); };
  for (let i = 1; i < nodes.length; i++) {
    const d = nodes.map((n, j) => [j, (n.x - nodes[i].x) ** 2 + (n.y - nodes[i].y) ** 2 + (n.z - nodes[i].z) ** 2] as const)
      .filter(([j]) => j !== i && j !== 0).sort((p, q) => p[1] - q[1]);
    add(i, d[0][0]);
    if (r() < 0.7) add(i, d[1][0]);
    if (i % 3 === 0) add(0, i);
  }
  const links = [1 + Math.floor(r() * count), 1 + Math.floor(r() * count), 1 + Math.floor(r() * count)];
  return { id, color, nodes, edges, out, angle: -Math.PI / 2, scale: 0, leaving: false, seed, cx: 0, cy: 0, depth: 1, r: 30, links };
}

const grey = (c: RGB): RGB => { const g = (c[0] + c[1] + c[2]) / 3; return [g * 0.7 + 40, g * 0.7 + 40, g * 0.7 + 45]; };
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const css = (c: RGB, a: number) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${Math.max(0, Math.min(1, a)).toFixed(3)})`;
const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

export function TableViz({ seats, speaking, phase, editable, onDropPersona, onRemove, onEdit, className, ref }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const seatEls = useRef(new Map<string, HTMLDivElement>());
  const live = useRef({ seats, speaking, phase, drop: null as number | null });
  const queue = useRef<((api: Engine) => void)[]>([]);
  const geo = useRef({ cx: 0, cy: 0, rx: 1, ry: 1 });
  const [drop, setDrop] = useState<number | null>(null);
  const dragId = useRef<string | null>(null);   // a seated persona being dragged round the table
  // the camera: world coordinates are drawn at screen = world * z + (x, y)
  // x/y start as NaN: the first frame centres the default zoom on the table
  const view = useRef({ z: DEFAULT_ZOOM, x: NaN, y: NaN });
  const pan = useRef<{ id: number; sx: number; sy: number; x: number; y: number } | null>(null);
  const [zoom, setZoom] = useState(DEFAULT_ZOOM);
  const [panning, setPanning] = useState(false);

  useEffect(() => { live.current = { seats, speaking, phase, drop }; }, [seats, speaking, phase, drop]);

  useImperativeHandle(ref, () => ({
    pulse: (id, kind = "content") => { if (queue.current.length < 40) queue.current.push((e) => e.pulse(id, kind)); },
    send: (from, to) => queue.current.push((e) => e.send(from, to, false, 0)),
    finale: (id) => queue.current.push((e) => e.finale(id)),
  }), []);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const clusters = new Map<string, Cluster>();
    const core = makeCluster("core", CORE_COLORS[1], 30, 3, CORE_COLORS);
    core.scale = 1;
    const sigs: EdgeSig[] = [];
    const packets: Packet[] = [];
    const sparks: Spark[] = [];
    const waves: Wave[] = [];
    let w = 0, h = 0, dpr = 1, raf = 0, last = performance.now(), time = 0, bloom = 0, pulseCount = 0;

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

    const fire = (cl: Cluster, from?: number) => {
      const i = from ?? Math.floor(Math.random() * cl.nodes.length);
      cl.nodes[i].energy = Math.min(1.4, cl.nodes[i].energy + 0.7);
      for (const e of cl.out[i]) if (sigs.length < 500 && Math.random() < 0.8) sigs.push({ cl, e, t: 0, v: 0.9 + Math.random() * 0.8 });
    };
    const burst = (cl: Cluster, n: number) => { for (let k = 0; k < n; k++) fire(cl); for (const nd of cl.nodes) nd.energy = Math.min(1.4, nd.energy + 0.35); };
    const point = (id: string) => {
      if (id === "core") return { x: core.cx, y: core.cy, c: CORE_COLORS[0] };
      if (id === "user") return { x: geo.current.cx, y: h + 30, c: USER };
      const cl = clusters.get(id);
      return cl ? { x: cl.cx, y: cl.cy, c: cl.color } : null;
    };
    const engine: Engine = {
      pulse(id, kind) {
        const cl = clusters.get(id);
        if (!cl) return;
        fire(cl);
        if (kind === "content" && ++pulseCount % 5 === 0) engine.send(id, "core", true, 0);
      },
      send(from, to, small, delay) {
        const a = point(from), b = point(to);
        if (!a || !b) return;
        packets.push({ from, to, t: 0, delay, dur: small ? 0.9 : 1.25, a: a.c, b: b.c, small });
      },
      finale(id) {
        let k = 0;
        for (const cl of clusters.values()) if (cl.id !== id) engine.send(cl.id, "core", false, 0.15 * k++);
        engine.send(id, "core", false, 0.15 * k + 0.2);
        bloom = Math.max(bloom, 0.3);
      },
    };

    const arc = (pa: { x: number; y: number }, pb: { x: number; y: number }, t: number, small: boolean) => {
      // a curve that bows towards (and over) the core, so handoffs read as passing through the shared task
      const mx = (pa.x + pb.x) / 2, my = (pa.y + pb.y) / 2;
      const k = small ? 0.15 : 0.55;
      const cx = mx + (core.cx - mx) * k, cy = my + (core.cy - my) * k - (small ? 0 : 40);
      const u = 1 - t;
      return { x: u * u * pa.x + 2 * u * t * cx + t * t * pb.x, y: u * u * pa.y + 2 * u * t * cy + t * t * pb.y };
    };

    const project = (cl: Cluster, R: number, spin: number) => {
      const cA = Math.cos(spin), sA = Math.sin(spin), tilt = 0.35 + Math.sin(time * 0.3 + cl.seed) * 0.1;
      const cT = Math.cos(tilt), sT = Math.sin(tilt);
      for (const n of cl.nodes) {
        const x = n.x * cA + n.z * sA;
        let z = -n.x * sA + n.z * cA;
        const y = n.y * cT - z * sT;
        z = n.y * sT + z * cT;
        const s = 2.6 / (2.6 + z);
        n.px = cl.cx + x * R * s;
        n.py = cl.cy + y * R * s;
        n.s = s;
      }
    };

    const drawCluster = (cl: Cluster, ph: TablePhase, speaker: boolean, dt: number) => {
      const fade = cl.scale;
      // edges
      ctx.lineWidth = 0.7;
      for (const [a, b] of cl.edges) {
        const na = cl.nodes[a], nb = cl.nodes[b];
        const glow = Math.max(na.energy, nb.energy);
        const alpha = (0.16 + glow * 0.5) * ((na.s + nb.s) / 2 - 0.45) * fade;
        if (alpha < 0.005) continue;
        ctx.strokeStyle = css(ph === "offline" ? grey(na.c) : na.c, alpha);
        ctx.beginPath(); ctx.moveTo(na.px, na.py); ctx.lineTo(nb.px, nb.py); ctx.stroke();
      }
      ctx.globalCompositeOperation = "lighter";
      // the speaker's aura
      if (speaker) {
        const R = cl.r * 2.1;
        const g = ctx.createRadialGradient(cl.cx, cl.cy, 0, cl.cx, cl.cy, R);
        g.addColorStop(0, css(cl.color, 0.18)); g.addColorStop(1, css(cl.color, 0));
        ctx.fillStyle = g; ctx.beginPath(); ctx.arc(cl.cx, cl.cy, R, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = css(cl.color, 0.7); ctx.lineWidth = 1.4;
        for (let k = 0; k < 3; k++) {
          const a0 = time * 1.6 + (k * Math.PI * 2) / 3;
          ctx.beginPath(); ctx.ellipse(cl.cx, cl.cy, cl.r * 1.45, cl.r * 1.45 * 0.92, 0, a0, a0 + 0.9); ctx.stroke();
        }
      }
      // nodes
      for (const n of cl.nodes) {
        const e = Math.min(1, n.energy);
        const c = ph === "offline" ? grey(n.c) : n.c;
        const base = 1.5 * n.s * (0.6 + fade * 0.4);
        if (e > 0.05) {
          const rad = base * (4 + e * 7);
          const g = ctx.createRadialGradient(n.px, n.py, 0, n.px, n.py, rad);
          g.addColorStop(0, css(c, 0.55 * e * fade)); g.addColorStop(1, css(c, 0));
          ctx.fillStyle = g; ctx.beginPath(); ctx.arc(n.px, n.py, rad, 0, Math.PI * 2); ctx.fill();
        }
        const lum = (0.45 + e * 0.7) * (n.s - 0.15) * fade;
        ctx.fillStyle = `rgba(${Math.round(c[0] * 0.65 + 90 * e)},${Math.round(c[1] * 0.65 + 90 * e)},${Math.round(c[2] * 0.65 + 90 * e)},${Math.min(1, lum).toFixed(3)})`;
        ctx.beginPath(); ctx.arc(n.px, n.py, base * (1 + e * 0.6), 0, Math.PI * 2); ctx.fill();
        n.energy *= Math.pow(ph === "offline" ? 0.5 : 0.1, dt);
      }
      ctx.globalCompositeOperation = "source-over";
    };

    const frame = (now: number) => {
      const dt = Math.min(0.05, (now - last) / 1000) * (reduced ? 0.4 : 1);
      last = now;
      time += dt;
      const { seats: list, speaking: speaker, phase: ph, drop: dropAt } = live.current;
      while (queue.current.length) queue.current.shift()!(engine);

      // ---- seat the clusters ----
      for (const [i, p] of list.entries()) {
        let cl = clusters.get(p.id);
        if (!cl || cl.leaving) {
          cl = makeCluster(p.id, rgb(p.color), 16, Array.from(p.id).reduce((a, ch) => a + ch.charCodeAt(0), 0) + i);
          cl.angle = -Math.PI / 2 + (i * Math.PI * 2) / Math.max(1, list.length);
          clusters.set(p.id, cl);
          burst(cl, 3);
        }
        cl.color = rgb(p.color);
        for (const n of cl.nodes) n.c = cl.color;
      }
      for (const cl of clusters.values()) if (!list.some((p) => p.id === cl.id)) cl.leaving = true;

      const g = geo.current;
      g.cx = w / 2; g.cy = h * 0.46;
      g.rx = Math.min(w * 0.36, 380); g.ry = Math.min(h * 0.33, g.rx * 0.55);
      const cam = view.current;
      if (Number.isNaN(cam.x) && w > 0) { cam.x = g.cx * (1 - cam.z); cam.y = g.cy * (1 - cam.z); }
      const drift = Math.sin(time * 0.06) * 0.1;
      const dragging = dropAt !== null ? dragId.current : null;
      const base = dragging ? list.filter((p) => p.id !== dragging) : list;
      const n = base.length + (dropAt !== null ? 1 : 0);
      const ordered = [...clusters.values()];
      for (const cl of ordered) {
        let idx = base.findIndex((p) => p.id === cl.id);
        if (idx >= 0 && dropAt !== null && idx >= dropAt) idx += 1;   // make room where a persona is being dropped
        if (dropAt !== null && cl.id === dragging) idx = dropAt;
        if (idx >= 0) cl.angle += wrap(-Math.PI / 2 + (idx * Math.PI * 2) / Math.max(1, n) - cl.angle) * Math.min(1, dt * 5);
        cl.scale += ((cl.leaving ? 0 : 1) - cl.scale) * Math.min(1, dt * (cl.leaving ? 8 : 4));
        if (cl.leaving && cl.scale < 0.02) { clusters.delete(cl.id); continue; }
        const a = cl.angle + drift;
        cl.cx = g.cx + g.rx * Math.cos(a);
        cl.cy = g.cy + g.ry * Math.sin(a);
        cl.depth = 0.84 + 0.16 * Math.sin(a);
        cl.r = 30 * cl.depth * (0.4 + cl.scale * 0.6);
        project(cl, cl.r, time * (cl.id === speaker ? 0.9 : 0.35) + cl.seed);
        const el = seatEls.current.get(cl.id);
        if (el) {
          const v = view.current;
          el.style.transform = `translate3d(${cl.cx * v.z + v.x}px, ${cl.cy * v.z + v.y}px, 0) translate(-50%, -18px) scale(${(cl.depth * cl.scale * v.z).toFixed(3)})`;
          el.style.zIndex = String(Math.round(cl.depth * 100));
          el.style.opacity = cl.scale.toFixed(3);
        }
      }
      core.cx = g.cx; core.cy = g.cy;
      core.r = Math.min(54, g.ry * 0.42) * (1 + bloom * 0.25);
      project(core, core.r, time * (ph === "running" ? 0.5 : 0.22));

      // ---- ambient activity ----
      const rate = ph === "running" ? 1 : ph === "idle" ? 0.5 : 0;
      for (const cl of clusters.values()) {
        const r = (cl.id === speaker ? 7 : 0.5) * rate;
        if (Math.random() < r * dt) fire(cl);
      }
      if (Math.random() < (ph === "running" ? 3 : rate) * dt) fire(core);
      if (rate && clusters.size && Math.random() < 0.35 * rate * dt) {
        const all = [...clusters.values()];
        const cl = all[Math.floor(Math.random() * all.length)];
        if (Math.random() < 0.5) engine.send(cl.id, "core", true, 0); else engine.send("core", cl.id, true, 0);
      }
      if (ph === "loading") for (const nd of core.nodes) nd.energy = Math.max(nd.energy, Math.max(0, Math.sin(time * 3 - nd.y * 3)) ** 6 * 0.9);
      bloom *= Math.pow(0.35, dt);

      // ---- draw ----
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const v = view.current;
      ctx.setTransform(dpr * v.z, 0, 0, dpr * v.z, dpr * v.x, dpr * v.y);

      // the table: a faint turning ring
      ctx.save();
      ctx.setLineDash([2, 7]);
      ctx.lineDashOffset = -time * 6;
      ctx.lineWidth = 1;
      ctx.strokeStyle = dropAt !== null ? "rgba(50,145,255,0.55)" : "rgba(255,255,255,0.09)";
      ctx.beginPath(); ctx.ellipse(g.cx, g.cy, g.rx, g.ry, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
      if (dropAt !== null) {
        const a = -Math.PI / 2 + (dropAt * Math.PI * 2) / Math.max(1, n) + drift;
        const x = g.cx + g.rx * Math.cos(a), y = g.cy + g.ry * Math.sin(a);
        const pr = 22 + Math.sin(time * 5) * 3;
        ctx.strokeStyle = "rgba(50,145,255,0.8)"; ctx.setLineDash([3, 4]); ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.arc(x, y, pr, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
      }

      // links: every persona is wired to the core, and to its neighbours
      const seated = list.map((p) => clusters.get(p.id)).filter(Boolean) as Cluster[];
      ctx.lineWidth = 0.6;
      for (const [i, cl] of seated.entries()) {
        const hot = cl.id === speaker ? 1 : 0;
        for (let k = 0; k < cl.links.length; k++) {
          const a = cl.nodes[cl.links[k]], b = core.nodes[1 + ((cl.links[k] * 7 + k * 5 + i) % (core.nodes.length - 1))];
          const grad = ctx.createLinearGradient(a.px, a.py, b.px, b.py);
          const c = ph === "offline" ? grey(cl.color) : cl.color;
          grad.addColorStop(0, css(c, (0.12 + hot * 0.2) * cl.scale));
          grad.addColorStop(1, css(core.nodes[1].c, 0.04));
          ctx.strokeStyle = grad;
          ctx.beginPath(); ctx.moveTo(a.px, a.py); ctx.lineTo(b.px, b.py); ctx.stroke();
        }
        if (seated.length > 2 || i === 0) {
          const nb = seated[(i + 1) % seated.length];
          if (nb && nb !== cl) {
            ctx.strokeStyle = css(mix(cl.color, nb.color, 0.5), 0.06 * Math.min(cl.scale, nb.scale));
            ctx.beginPath(); ctx.moveTo(cl.cx, cl.cy); ctx.lineTo(nb.cx, nb.cy); ctx.stroke();
          }
        }
      }

      // signals inside clusters
      ctx.globalCompositeOperation = "lighter";
      for (let i = sigs.length - 1; i >= 0; i--) {
        const sg = sigs[i];
        sg.t += dt * sg.v * 2.2;
        const [ia, ib] = sg.cl.edges[sg.e];
        if (sg.t >= 1 || !clusters.has(sg.cl.id) && sg.cl !== core) {
          sigs.splice(i, 1);
          if (sg.t >= 1) {
            const nb = sg.cl.nodes[ib];
            nb.energy = Math.min(1.4, nb.energy + 0.6);
            if (Math.random() < 0.45) fire(sg.cl, ib);
          }
          continue;
        }
        const a = sg.cl.nodes[ia], b = sg.cl.nodes[ib];
        const x = a.px + (b.px - a.px) * sg.t, y = a.py + (b.py - a.py) * sg.t;
        const c = ph === "offline" ? grey(a.c) : a.c;
        ctx.fillStyle = css(c, 0.95);
        ctx.beginPath(); ctx.arc(x, y, 1.3, 0, Math.PI * 2); ctx.fill();
      }
      ctx.globalCompositeOperation = "source-over";

      // clusters, back to front, with the core in the middle of the order
      const back = [...clusters.values()].filter((c) => c.depth < 0.84).sort((p, q) => p.depth - q.depth);
      const front = [...clusters.values()].filter((c) => c.depth >= 0.84).sort((p, q) => p.depth - q.depth);
      for (const cl of back) drawCluster(cl, ph, cl.id === speaker, dt);
      // the core's glow
      ctx.globalCompositeOperation = "lighter";
      const cg = ctx.createRadialGradient(core.cx, core.cy, 0, core.cx, core.cy, core.r * (1.9 + bloom * 1.5));
      cg.addColorStop(0, `rgba(50,145,255,${(0.08 + bloom * 0.35 + (ph === "running" ? 0.05 : 0)).toFixed(3)})`);
      cg.addColorStop(0.6, `rgba(139,92,246,${(0.04 + bloom * 0.15).toFixed(3)})`);
      cg.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = cg; ctx.beginPath(); ctx.arc(core.cx, core.cy, core.r * (1.9 + bloom * 1.5), 0, Math.PI * 2); ctx.fill();
      ctx.globalCompositeOperation = "source-over";
      drawCluster(core, ph, false, dt);
      for (const cl of front) drawCluster(cl, ph, cl.id === speaker, dt);

      // packets: work passed between personas
      ctx.globalCompositeOperation = "lighter";
      for (let i = packets.length - 1; i >= 0; i--) {
        const pk = packets[i];
        if (pk.delay > 0) { pk.delay -= dt; continue; }
        const pa = point(pk.from), pb = point(pk.to);
        if (!pa || !pb) { packets.splice(i, 1); continue; }
        pk.t += dt / pk.dur;
        const t = Math.min(1, pk.t);
        const ease = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
        const trail = pk.small ? 6 : 16;
        for (let k = trail; k >= 0; k--) {
          const tt = Math.max(0, ease - k * (pk.small ? 0.025 : 0.018));
          const p = arc(pa, pb, tt, pk.small);
          const c = mix(pk.a, pk.b, tt);
          const f = 1 - k / (trail + 1);
          ctx.fillStyle = css(ph === "offline" ? grey(c) : c, (pk.small ? 0.45 : 0.75) * f);
          ctx.beginPath(); ctx.arc(p.x, p.y, (pk.small ? 1.2 : 2.6) * f + 0.4, 0, Math.PI * 2); ctx.fill();
        }
        const head = arc(pa, pb, ease, pk.small);
        const hc = mix(pk.a, pk.b, ease);
        if (!pk.small) {
          const hg = ctx.createRadialGradient(head.x, head.y, 0, head.x, head.y, 16);
          hg.addColorStop(0, css(hc, 0.7)); hg.addColorStop(1, css(hc, 0));
          ctx.fillStyle = hg; ctx.beginPath(); ctx.arc(head.x, head.y, 16, 0, Math.PI * 2); ctx.fill();
          if (sparks.length < 300 && Math.random() < 0.8) {
            sparks.push({ x: head.x, y: head.y, vx: (Math.random() - 0.5) * 40, vy: (Math.random() - 0.5) * 40, life: 1, c: hc });
          }
        }
        if (pk.t >= 1) {
          packets.splice(i, 1);
          const target = pk.to === "core" ? core : clusters.get(pk.to);
          if (target) {
            burst(target, pk.small ? 1 : 5);
            if (!pk.small) waves.push({ x: pb.x, y: pb.y, r: target.r * 0.6, max: target.r * 2.4, life: 1, c: pk.b });
            if (pk.to === "core" && !pk.small) bloom = Math.min(1.2, bloom + 0.35);
          }
        }
      }
      for (let i = sparks.length - 1; i >= 0; i--) {
        const s = sparks[i];
        s.life -= dt * 1.6;
        if (s.life <= 0) { sparks.splice(i, 1); continue; }
        s.x += s.vx * dt; s.y += s.vy * dt; s.vx *= 0.96; s.vy *= 0.96;
        ctx.fillStyle = css(s.c, s.life * 0.6);
        ctx.beginPath(); ctx.arc(s.x, s.y, 0.9, 0, Math.PI * 2); ctx.fill();
      }
      for (let i = waves.length - 1; i >= 0; i--) {
        const wv = waves[i];
        wv.life -= dt * 1.4;
        if (wv.life <= 0) { waves.splice(i, 1); continue; }
        const r = wv.max - (wv.max - wv.r) * wv.life;
        ctx.strokeStyle = css(wv.c, wv.life * 0.5); ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.ellipse(wv.x, wv.y, r, r * 0.92, 0, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.globalCompositeOperation = "source-over";
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, []);

  // where on the ring a dragged persona would go
  const dropIndex = (e: React.DragEvent) => {
    const rect = wrapRef.current!.getBoundingClientRect();
    const g = geo.current;
    const v = view.current;
    const wx = (e.clientX - rect.left - v.x) / v.z, wy = (e.clientY - rect.top - v.y) / v.z;
    const x = (wx - g.cx) / g.rx, y = (wy - g.cy) / g.ry;
    const dragged = live.current.seats.filter((p) => !(dragId.current && p.id === dragId.current));
    const n = dragged.length + 1;
    const turn = ((Math.atan2(y, x) + Math.PI / 2) % (Math.PI * 2) + Math.PI * 2) % (Math.PI * 2);
    return Math.round((turn / (Math.PI * 2)) * n) % n;
  };
  // ---- zoom and pan ----
  const zoomAt = useCallback((factor: number, mx?: number, my?: number) => {
    const el = wrapRef.current;
    if (!el) return;
    const v = view.current;
    if (Number.isNaN(v.x)) return;
    const px = mx ?? el.clientWidth / 2, py = my ?? el.clientHeight / 2;
    const z = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, v.z * factor));
    v.x = px - (px - v.x) * (z / v.z);
    v.y = py - (py - v.y) * (z / v.z);
    v.z = z;
    setZoom(z);
  }, []);
  const resetView = useCallback(() => { view.current = { z: DEFAULT_ZOOM, x: NaN, y: NaN }; setZoom(DEFAULT_ZOOM); }, []);

  useEffect(() => {
    const el = wrapRef.current!;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      if (e.ctrlKey || e.metaKey || Math.abs(e.deltaY) >= Math.abs(e.deltaX)) {
        // mouse wheel or trackpad pinch: zoom towards the pointer
        const d = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
        zoomAt(Math.exp(-d * (e.ctrlKey ? 0.01 : 0.0015)), e.clientX - rect.left, e.clientY - rect.top);
      } else {
        view.current.x -= e.deltaX;   // sideways trackpad swipe pans
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoomAt]);

  const onPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0 || e.target !== canvasRef.current) return;   // only drag the empty background
    const v = view.current;
    pan.current = { id: e.pointerId, sx: e.clientX, sy: e.clientY, x: v.x, y: v.y };
    e.currentTarget.setPointerCapture(e.pointerId);
    setPanning(true);
  };
  const onPointerMove = (e: React.PointerEvent) => {
    const p = pan.current;
    if (!p || p.id !== e.pointerId) return;
    view.current.x = p.x + e.clientX - p.sx;
    view.current.y = p.y + e.clientY - p.sy;
  };
  const endPan = (e: React.PointerEvent) => {
    if (pan.current?.id !== e.pointerId) return;
    pan.current = null;
    setPanning(false);
  };

  const accepts = (e: React.DragEvent) => editable && e.dataTransfer.types.includes(PERSONA_MIME);

  return (
    <div
      ref={wrapRef}
      className={cn("relative isolate overflow-hidden", panning ? "cursor-grabbing" : "cursor-grab", className)}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endPan}
      onPointerCancel={endPan}
      onDoubleClick={(e) => { if (e.target === canvasRef.current) resetView(); }}
      onDragOver={(e) => { if (!accepts(e)) return; e.preventDefault(); e.dataTransfer.dropEffect = "move"; const i = dropIndex(e); if (i !== drop) setDrop(i); }}
      onDragLeave={(e) => { if (!wrapRef.current?.contains(e.relatedTarget as Node)) setDrop(null); }}
      onDrop={(e) => {
        if (!accepts(e)) return;
        e.preventDefault();
        const id = e.dataTransfer.getData(PERSONA_MIME);
        const i = dropIndex(e);
        setDrop(null);
        if (id) onDropPersona(id, i);
      }}
    >
      <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" aria-hidden="true" />
      {seats.map((p) => {
        const Icon = iconFor(p);
        const on = speaking === p.id;
        return (
          <div
            key={p.id}
            ref={(el) => { if (el) seatEls.current.set(p.id, el); else seatEls.current.delete(p.id); }}
            className="group absolute left-0 top-0 flex w-36 flex-col items-center"
            style={{ opacity: 0 }}
          >
            <button
              type="button"
              draggable={editable}
              onDragStart={(e) => { dragId.current = p.id; e.dataTransfer.setData(PERSONA_MIME, p.id); e.dataTransfer.setData("application/x-seat", p.id); e.dataTransfer.effectAllowed = "move"; }}
              onDragEnd={() => { dragId.current = null; setDrop(null); }}
              onClick={() => editable && onEdit(p)}
              className={cn("relative flex h-9 w-9 items-center justify-center rounded-full border bg-black/75 backdrop-blur transition-shadow",
                editable ? "cursor-grab active:cursor-grabbing" : "cursor-default")}
              style={{ borderColor: p.color + (on ? "" : "88"), boxShadow: on ? `0 0 18px ${p.color}aa` : `0 0 10px ${p.color}33`, color: p.color }}
              aria-label={editable ? `${p.name}: drag to move, click to edit` : p.name}
            >
              <Icon className="h-4 w-4" />
              {editable && (
                <span
                  role="button"
                  tabIndex={0}
                  onClick={(e) => { e.stopPropagation(); onRemove(p.id); }}
                  onKeyDown={(e) => { if (e.key === "Enter") { e.stopPropagation(); onRemove(p.id); } }}
                  className="absolute -right-2 -top-2 hidden h-4 w-4 items-center justify-center rounded-full border border-border-strong bg-surface-2 text-muted hover:text-foreground group-hover:flex"
                  aria-label={`Remove ${p.name}`}
                >
                  <X className="h-2.5 w-2.5" />
                </span>
              )}
            </button>
            <div className="pointer-events-none mt-7 text-center leading-tight">
              <div className={cn("text-[12.5px] font-medium", on ? "text-foreground" : "text-muted")}>{p.name}</div>
              <div className="font-mono text-[9.5px] uppercase tracking-wider text-subtle">
                {on ? <span style={{ color: p.color }}>speaking<Dots /></span> : p.role}
              </div>
            </div>
          </div>
        );
      })}
      {seats.length === 0 && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center pt-36 text-center text-[13px] text-subtle">
          Drag personas onto the table
        </div>
      )}
      <div className="absolute right-3 top-3 z-[200] flex items-center gap-0.5 rounded-lg border border-border bg-black/60 p-0.5 backdrop-blur"
        onPointerDown={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}>
        <ZoomButton label="Zoom out" onClick={() => zoomAt(1 / 1.25)} disabled={zoom <= MIN_ZOOM + 0.001}><Minus className="h-3.5 w-3.5" /></ZoomButton>
        <button type="button" onClick={resetView} title="Reset view (or double-click the table)"
          className="h-7 min-w-12 rounded-md px-1.5 font-mono text-[11px] text-muted transition-colors hover:bg-surface-3 hover:text-foreground">
          {Math.round(zoom * 100)}%
        </button>
        <ZoomButton label="Zoom in" onClick={() => zoomAt(1.25)} disabled={zoom >= MAX_ZOOM - 0.001}><Plus className="h-3.5 w-3.5" /></ZoomButton>
        <ZoomButton label="Fit the table" onClick={resetView}><Maximize2 className="h-3.5 w-3.5" /></ZoomButton>
      </div>
    </div>
  );
}

const MIN_ZOOM = 0.5, MAX_ZOOM = 3, DEFAULT_ZOOM = 1.1;

function ZoomButton({ label, onClick, disabled, children }: { label: string; onClick: () => void; disabled?: boolean; children: React.ReactNode }) {
  return (
    <button type="button" onClick={onClick} disabled={disabled} title={label} aria-label={label}
      className="flex h-7 w-7 items-center justify-center rounded-md text-muted transition-colors hover:bg-surface-3 hover:text-foreground disabled:opacity-35 disabled:hover:bg-transparent">
      {children}
    </button>
  );
}

function Dots() {
  return (
    <span className="ml-0.5 inline-flex gap-px">
      {[0, 1, 2].map((i) => <span key={i} className="animate-pulse-dot" style={{ animationDelay: `${i * 0.2}s` }}>.</span>)}
    </span>
  );
}

interface Engine {
  pulse: (id: string, kind: "content" | "reasoning") => void;
  send: (from: string, to: string, small: boolean, delay: number) => void;
  finale: (id: string) => void;
}
