"use client";

// Shutting the PC down from the dashboard: a header button that asks first, and a banner on every
// page while the countdown runs (with Cancel), then once the PC has gone.
import { Power, X } from "lucide-react";
import { Dialog } from "radix-ui";
import { useEffect, useState } from "react";
import { api, type PowerState } from "@/lib/api";
import { useLive } from "./live-provider";
import { Button } from "./ui";

export function PowerButton() {
  const { connected, shutdown, setPower } = useLive();
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      setPower(await api<PowerState>("/power/shutdown", { method: "POST" }));
      setOpen(false);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Dialog.Root open={open} onOpenChange={(o) => { setOpen(o); setError(null); }}>
      <Dialog.Trigger asChild>
        <button disabled={!connected || !!shutdown} aria-label="Shut down the PC"
          className="inline-flex h-8 items-center gap-1.5 rounded-lg px-3 text-[13px] text-muted transition-colors hover:bg-danger/10 hover:text-[#ff8a8e] disabled:pointer-events-none disabled:opacity-40">
          <Power className="h-3.5 w-3.5" /> Shut down
        </button>
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-[300] bg-black/70 backdrop-blur-sm" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-[310] w-[min(420px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-border-strong bg-surface p-5 shadow-2xl focus:outline-none">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 rounded-full bg-danger/10 p-2 text-[#ff8a8e]"><Power className="h-4 w-4" /></div>
            <div className="flex-1">
              <Dialog.Title className="text-[15px] font-medium">Shut down the PC?</Dialog.Title>
              <Dialog.Description className="mt-1.5 text-[13px] leading-relaxed text-muted">
                Windows shuts down in 20 seconds, and you can cancel until then. The model is unloaded first,
                and any reply still being written is stopped. The desk robots can&apos;t reach the model until the PC
                is on again, which needs its power button.
              </Dialog.Description>
            </div>
            <Dialog.Close className="rounded-md p-1 text-subtle hover:bg-surface-3 hover:text-foreground" aria-label="Close"><X className="h-4 w-4" /></Dialog.Close>
          </div>
          {error && <p className="mt-3 rounded-lg border border-danger/30 bg-danger/10 px-3 py-2 text-[12.5px] text-[#ff8a8e]">{error}</p>}
          <div className="mt-5 flex justify-end gap-2">
            <Dialog.Close asChild><Button size="sm" variant="secondary">Keep it on</Button></Dialog.Close>
            <Button size="sm" variant="danger" onClick={start} disabled={busy}>
              <Power className="h-3.5 w-3.5" /> {busy ? "Starting…" : "Shut down"}
            </Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

export function PowerBanner() {
  const { connected, shutdown, setPower } = useLive();
  const [now, setNow] = useState(0);   // set from the clock once a shutdown starts
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!shutdown) return;
    const tick = () => setNow(Date.now());
    tick();
    const t = setInterval(tick, 250);
    return () => clearInterval(t);
  }, [shutdown]);

  if (!shutdown || !now) return null;
  const left = Math.max(0, Math.ceil((shutdown.deadline - now) / 1000));
  const gone = !connected || left === 0;

  const cancel = async () => {
    setCancelling(true);
    setError(null);
    try {
      setPower(await api<PowerState>("/power/cancel", { method: "POST" }));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setCancelling(false);
    }
  };

  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-5 z-[400] flex justify-center px-4">
      <div className="pointer-events-auto flex items-center gap-3 rounded-xl border border-danger/40 bg-surface/95 px-4 py-2.5 text-[13px] shadow-2xl backdrop-blur-md">
        <Power className="h-4 w-4 shrink-0 text-[#ff8a8e]" />
        {gone ? (
          <span>{connected ? "The PC is shutting down…" : "The PC has shut down. Press its power button to turn it on again."}</span>
        ) : (
          <>
            <span>The PC shuts down in <span className="font-mono tabular-nums">{left}</span> s{left <= 6 ? ", unloading the model" : ""}.</span>
            <Button size="sm" variant="secondary" onClick={cancel} disabled={cancelling}>{cancelling ? "Cancelling…" : "Cancel"}</Button>
          </>
        )}
        {error && <span className="text-[#ff8a8e]">{error}</span>}
      </div>
    </div>
  );
}
