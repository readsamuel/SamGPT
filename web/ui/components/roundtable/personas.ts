// Persona look-up tables and the same reply parsing the server uses, for display.
import {
  Bot, Brain, ChartColumn, ClipboardList, CodeXml, Compass, Crown, Feather, GraduationCap, Hammer, HeartHandshake,
  Lightbulb, Microscope, Palette, Rocket, Scale, Search, ShieldAlert, Sparkles, Swords, UserRound, Users,
  type LucideIcon,
} from "lucide-react";
import type { Persona } from "@/lib/api";

export const ICONS: Record<string, LucideIcon> = {
  Crown, Microscope, CodeXml, ShieldAlert, Palette, Lightbulb, ClipboardList, Swords, GraduationCap, ChartColumn,
  Feather, Scale, Brain, Rocket, Compass, Hammer, HeartHandshake, Bot, Sparkles, Search, Users, UserRound,
};

export const COLORS = [
  "#50e3c2", "#3291ff", "#8b5cf6", "#e5484d", "#ff7ab2", "#f5a524",
  "#45a557", "#ff8a4c", "#7cb7ff", "#c4a7ff", "#ffcb6b", "#62c073",
];

export const DEFAULT_SEATS = ["lead", "researcher", "engineer", "critic"];
export const MAX_SEATS = 6;

export function iconFor(p: Pick<Persona, "icon">): LucideIcon {
  return ICONS[p.icon] ?? UserRound;
}

export function rgb(hex: string): [number, number, number] {
  const n = parseInt(hex.replace("#", ""), 16);
  return Number.isNaN(n) ? [50, 145, 255] : [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

const HANDOFF = /^[ \t*_>]*(?:→|->|=>|➡️?)\s*\**@?([^:\n*]{1,40}?)\**\s*:\s*(.+?)\s*$/gm;
const FINAL = /^[ \t*_#>]*FINAL(?:\s+ANSWER)?\s*\**\s*:\s*\**/im;

/** A turn's text without its handoff line or FINAL answer (those are shown separately). */
export function turnBody(text: string): { body: string; final: string | null } {
  const fm = FINAL.exec(text);
  if (fm) return { body: text.slice(0, fm.index).trim(), final: text.slice(fm.index + fm[0].length).trim() };
  const all = [...text.matchAll(HANDOFF)];
  if (!all.length) return { body: text.trim(), final: null };
  const m = all[all.length - 1];
  return { body: (text.slice(0, m.index) + text.slice((m.index ?? 0) + m[0].length)).trim(), final: null };
}
