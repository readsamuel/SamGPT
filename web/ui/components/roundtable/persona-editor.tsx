"use client";

import { Trash2, X } from "lucide-react";
import { Dialog } from "radix-ui";
import { useState } from "react";
import type { Persona } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Button } from "../ui";
import { COLORS, ICONS } from "./personas";

interface Props {
  persona: Persona | null;   // null: closed; id "" for a new one
  onClose: () => void;
  onSave: (p: Persona) => Promise<void>;
  onDelete: (p: Persona) => Promise<void>;
}

export function PersonaEditor({ persona, onClose, onSave, onDelete }: Props) {
  return (
    <Dialog.Root open={persona !== null} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[300] bg-black/70 backdrop-blur-sm" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[310] w-[min(560px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-border-strong bg-surface p-5 shadow-2xl focus:outline-none">
          {persona && <Form key={persona.id || "new"} persona={persona} onClose={onClose} onSave={onSave} onDelete={onDelete} />}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function Form({ persona, onClose, onSave, onDelete }: Props & { persona: Persona }) {
  const [p, setP] = useState<Persona>(persona);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isNew = !persona.id;
  const set = (patch: Partial<Persona>) => setP((cur) => ({ ...cur, ...patch }));
  const Icon = ICONS[p.icon] ?? ICONS.UserRound;

  const save = async () => {
    if (!p.name.trim()) { setError("Give the persona a name."); return; }
    setBusy(true);
    try { await onSave(p); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  };

  return (
    <>
      <div className="flex items-start gap-3">
        <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-full border bg-black"
          style={{ borderColor: p.color, color: p.color, boxShadow: `0 0 18px ${p.color}55` }}>
          <Icon className="h-5 w-5" />
        </div>
        <div className="min-w-0 flex-1">
          <Dialog.Title className="text-[15px] font-semibold">{isNew ? "New persona" : persona.builtin ? `Customise ${persona.name}` : `Edit ${persona.name}`}</Dialog.Title>
          <Dialog.Description className="mt-0.5 text-[13px] text-subtle">
            {persona.builtin ? "Built-in personas stay as they are: saving makes your own copy." : "Who they are and how they should behave at the table."}
          </Dialog.Description>
        </div>
        <Dialog.Close className="rounded-md p-1 text-subtle hover:bg-surface-3 hover:text-foreground" aria-label="Close"><X className="h-4 w-4" /></Dialog.Close>
      </div>

      <div className="mt-5 grid grid-cols-2 gap-3">
        <Field label="Name">
          <input value={p.name} onChange={(e) => set({ name: e.target.value })} maxLength={40} autoFocus className={input} placeholder="e.g. Historian" />
        </Field>
        <Field label="Role">
          <input value={p.role} onChange={(e) => set({ role: e.target.value })} maxLength={60} className={input} placeholder="e.g. Knows the history" />
        </Field>
      </div>
      <Field label="Instructions" className="mt-3">
        <textarea value={p.prompt} onChange={(e) => set({ prompt: e.target.value })} maxLength={1500} rows={5}
          className={cn(input, "h-auto resize-none py-2 leading-relaxed")}
          placeholder="What they care about, what they bring to the discussion, how they talk." />
      </Field>
      <div className="mt-3 grid grid-cols-[auto_1fr] items-start gap-x-4 gap-y-3">
        <span className="pt-1.5 text-xs text-subtle">Colour</span>
        <div className="flex flex-wrap gap-1.5">
          {COLORS.map((c) => (
            <button key={c} onClick={() => set({ color: c })} aria-label={c}
              className={cn("h-6 w-6 rounded-full border-2 transition-transform hover:scale-110", p.color === c ? "border-white" : "border-transparent")}
              style={{ background: c }} />
          ))}
        </div>
        <span className="pt-1.5 text-xs text-subtle">Icon</span>
        <div className="flex flex-wrap gap-1">
          {Object.entries(ICONS).map(([name, I]) => (
            <button key={name} onClick={() => set({ icon: name })} aria-label={name}
              className={cn("flex h-7 w-7 items-center justify-center rounded-md border transition-colors",
                p.icon === name ? "border-border-strong bg-surface-3 text-foreground" : "border-transparent text-subtle hover:bg-surface-2 hover:text-foreground")}
              style={p.icon === name ? { color: p.color } : undefined}>
              <I className="h-3.5 w-3.5" />
            </button>
          ))}
        </div>
      </div>

      {error && <div className="mt-3 text-[13px] text-[#ff8a8e]">{error}</div>}
      <div className="mt-5 flex items-center gap-2">
        {!isNew && !persona.builtin && (
          <Button variant="danger" size="sm" disabled={busy} onClick={async () => { setBusy(true); await onDelete(persona).finally(() => setBusy(false)); }}>
            <Trash2 className="h-3.5 w-3.5" /> Delete
          </Button>
        )}
        <div className="ml-auto flex gap-2">
          <Button variant="ghost" size="sm" onClick={onClose}>Cancel</Button>
          <Button variant="primary" size="sm" disabled={busy} onClick={save}>{persona.builtin ? "Save my copy" : "Save"}</Button>
        </div>
      </div>
    </>
  );
}

const input = "h-9 w-full rounded-lg border border-border-strong bg-black px-3 text-[13.5px] text-foreground placeholder:text-subtle focus:border-accent/60 focus:outline-none";

function Field({ label, children, className }: { label: string; children: React.ReactNode; className?: string }) {
  return (
    <label className={cn("block", className)}>
      <span className="mb-1 block text-xs text-subtle">{label}</span>
      {children}
    </label>
  );
}
