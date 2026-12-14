"use client";

// Personality for the desk robots: points you write yourself, added to what the model is told on
// every robot call. One box applies to every robot; a second one adds points for the selected robot.
// The built-in reply rules (short, spoken, plain text) always stay underneath.
import { Check, ChevronRight, Eye, Sparkles, X } from "lucide-react";
import { Dialog } from "radix-ui";
import { useEffect, useState } from "react";
import { api, type DeskbotPersonality, type DeskbotPrompt, type DeskbotRobot } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Button, Card } from "../ui";

const EXAMPLE = `- Dry, playful British humour; never sarcastic about me.
- Calls me "boss".
- Loves space and sneaks in the odd space fact.
- Keeps most answers under 25 words.`;

export function PersonalityCard({ robot, robotPersonality, onRobotSaved }: {
  robot: DeskbotRobot | null;
  robotPersonality: string | null | undefined;
  onRobotSaved: () => void;
}) {
  const [info, setInfo] = useState<DeskbotPersonality | null>(null);
  const [all, setAll] = useState("");
  const [mine, setMine] = useState("");
  const [saved, setSaved] = useState<"all" | "mine" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showRules, setShowRules] = useState(false);
  const [preview, setPreview] = useState<DeskbotPrompt | null>(null);

  useEffect(() => {
    api<DeskbotPersonality>("/deskbot/personality").then((d) => { setInfo(d); setAll(d.default); }).catch(() => {});
  }, []);
  useEffect(() => { setMine(robotPersonality ?? ""); }, [robot?.ip, robotPersonality]);
  useEffect(() => { if (!saved) return; const id = setTimeout(() => setSaved(null), 1800); return () => clearTimeout(id); }, [saved]);

  const max = info?.max_chars ?? 3000;
  const allDirty = info !== null && all.trim() !== info.default.trim();
  const mineDirty = mine.trim() !== (robotPersonality ?? "").trim();

  const saveAll = async () => {
    setError(null);
    try {
      const d = await api<{ default: string }>("/deskbot/personality", { method: "PUT", json: { text: all } });
      setInfo((i) => i && { ...i, default: d.default });
      setAll(d.default);
      setSaved("all");
    } catch (e) { setError((e as Error).message); }
  };
  const saveMine = async () => {
    if (!robot) return;
    setError(null);
    try {
      await api(`/deskbot/robots/${robot.ip}/personality`, { method: "PUT", json: { text: mine } });
      setSaved("mine");
      onRobotSaved();
    } catch (e) { setError((e as Error).message); }
  };
  const openPreview = async () => {
    try { setPreview(await api<DeskbotPrompt>(`/deskbot/prompt${robot ? `?ip=${robot.ip}` : ""}`)); }
    catch (e) { setError((e as Error).message); }
  };

  return (
    <Card className="overflow-hidden">
      <div className="flex h-11 items-center justify-between border-b border-border px-4">
        <span className="flex items-center gap-2 text-[13px] font-medium"><Sparkles className="h-3.5 w-3.5 text-[#b9a3ff]" /> Personality</span>
        <Button size="sm" variant="ghost" onClick={openPreview}><Eye className="h-3.5 w-3.5" /> See what the model gets</Button>
      </div>
      <div className="grid gap-4 p-4 lg:grid-cols-2">
        <Box
          title="Every robot"
          hint="Your points for all desk robots. Changes apply from the next question; no restart needed."
          value={all} onChange={setAll} max={max} dirty={allDirty} saved={saved === "all"} onSave={saveAll}
          placeholder={EXAMPLE}
        />
        <Box
          title={robot ? `Only ${robot.name ?? robot.ip}` : "One robot"}
          hint={robot ? "Extra points for this robot. Where they disagree with the ones for every robot, these win." : "Pick a robot above to give it its own extra points."}
          value={mine} onChange={setMine} max={max} dirty={mineDirty} saved={saved === "mine"} onSave={saveMine}
          disabled={!robot}
          placeholder={robot ? "- Grumpy in the mornings, cheerful after lunch.\n- Reminds me to drink water." : ""}
        />
      </div>
      {error && <div className="mx-4 mb-3 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[12.5px] text-[#ff8a8e]">{error}</div>}
      <div className="border-t border-border px-4 py-2.5">
        <button type="button" onClick={() => setShowRules((v) => !v)}
          className="inline-flex items-center gap-1.5 text-[12px] text-subtle transition-colors hover:text-muted">
          <ChevronRight className={cn("h-3.5 w-3.5 transition-transform", showRules && "rotate-90")} />
          Built-in rules, always applied underneath your points
        </button>
        {showRules && info && (
          <pre className="mt-2 max-h-64 overflow-auto whitespace-pre-wrap rounded-lg border border-border bg-black/40 p-3 font-mono text-[11.5px] leading-relaxed text-muted">{info.rules}</pre>
        )}
      </div>

      <Dialog.Root open={!!preview} onOpenChange={(o) => !o && setPreview(null)}>
        <Dialog.Portal>
          <Dialog.Overlay className="fixed inset-0 z-[300] bg-black/70 backdrop-blur-sm" />
          <Dialog.Content className="fixed left-1/2 top-1/2 z-[310] flex max-h-[85vh] w-[min(860px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 flex-col rounded-2xl border border-border-strong bg-surface shadow-2xl focus:outline-none">
            <div className="flex items-start justify-between gap-4 border-b border-border px-5 py-4">
              <div>
                <Dialog.Title className="text-[15px] font-medium">What the model gets{robot ? ` for ${robot.name ?? robot.ip}` : ""}</Dialog.Title>
                <Dialog.Description className="mt-1 text-[12.5px] text-muted">
                  The instructions sent with the next question, exactly as saved now.
                  {preview && preview.messages_after > 0 ? ` After them come the ${preview.messages_after} most recent messages of this robot's conversation, then the new question.` : " After them comes the new question."}
                </Dialog.Description>
              </div>
              <Dialog.Close className="rounded-md p-1 text-subtle hover:bg-surface-3 hover:text-foreground" aria-label="Close"><X className="h-4 w-4" /></Dialog.Close>
            </div>
            <pre className="flex-1 overflow-auto whitespace-pre-wrap px-5 py-4 font-mono text-[12px] leading-relaxed text-[#cfcfcf]">{preview?.prompt}</pre>
            {preview && (
              <div className="border-t border-border px-5 py-3 text-[12px] text-muted">
                The new question is sent with the date and time in front, like this:{" "}
                <span className="whitespace-pre-wrap font-mono text-[11.5px] text-foreground">{preview.stamp}</span>.
                It sits on the newest message, not in the instructions, so the instructions never change and the model can reuse its work on them.
              </div>
            )}
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </Card>
  );
}

function Box({ title, hint, value, onChange, max, dirty, saved, onSave, disabled, placeholder }: {
  title: string; hint: string; value: string; onChange: (v: string) => void; max: number; dirty: boolean;
  saved: boolean; onSave: () => void; disabled?: boolean; placeholder: string;
}) {
  return (
    <div className={cn("flex flex-col", disabled && "opacity-50")}>
      <div className="text-[13px] font-medium text-foreground">{title}</div>
      <p className="mt-0.5 text-[12px] leading-relaxed text-subtle">{hint}</p>
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value.slice(0, max))}
        onKeyDown={(e) => { if ((e.metaKey || e.ctrlKey) && e.key === "s") { e.preventDefault(); if (dirty) onSave(); } }}
        disabled={disabled}
        rows={6}
        placeholder={placeholder}
        className="mt-2 w-full resize-y rounded-lg border border-border bg-black/40 px-3 py-2 text-[13px] leading-relaxed text-foreground placeholder:text-subtle/70 focus:border-border-strong focus:outline-none"
      />
      <div className="mt-2 flex items-center justify-between">
        <span className="font-mono text-[11px] text-subtle">{value.length.toLocaleString()} / {max.toLocaleString()}</span>
        <Button size="sm" variant={dirty ? "primary" : "secondary"} onClick={onSave} disabled={disabled || !dirty}>
          {saved ? <><Check className="h-3.5 w-3.5" /> Saved</> : "Save"}
        </Button>
      </div>
    </div>
  );
}
