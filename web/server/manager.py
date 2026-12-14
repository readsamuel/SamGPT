"""Runs at most one model at a time and keeps track of exactly what's on the GPU.

States: idle -> loading -> ready -> (generating) -> unloading -> idle, or error.

- One lock serialises loading, unloading and generation, so two models can never be
  loaded together and a model is never unloaded mid-reply without cancelling it first.
- Before loading, it checks there's enough free VRAM and RAM. Anything else on the GPU
  (e.g. the qwen-server tmux job) is detected and the load refused unless forced.
- Unloading ends the worker process (gracefully, then terminate, then kill) and then
  checks that the GPU's used memory really fell back to what it was before loading.
- A worker that dies unexpectedly is noticed at once: requests in flight get an error,
  the state becomes "error", and the next load starts clean.
"""

import asyncio
import contextlib
import json
import os
import sys
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import psutil

from server import registry, store, system

WEB = Path(__file__).resolve().parents[1]
LOGS = store.DATA / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
LOAD_TIMEOUT = 900       # seconds; the first load after a reboot reads 35 GB from disk
VRAM_SLACK_GB = 0.35     # how close to the pre-load VRAM counts as "fully freed"


class LoadError(Exception):
    pass


class Manager:
    def __init__(self):
        self.proc: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()
        self.pending: dict[str, asyncio.Queue] = {}
        self.reader: asyncio.Task | None = None
        self.load_task: asyncio.Task | None = None
        self.listeners: list = []
        self.waiting = 0
        self.last_used = time.time()
        self.load_seconds = {e["model"]: e["seconds"] for e in store.events()
                             if e["kind"] == "loaded" and "seconds" in e}
        self.state = {"status": "idle", "model": None, "config": None, "pid": None, "since": time.time(),
                      "error": None, "load_started": None, "expected_load_s": None,
                      "vram_before_gb": None, "vram_model_gb": None, "active": None, "queued": 0,
                      "last_unload": None, "loaded_at": None}

    # ---- state ----
    def snapshot(self) -> dict:
        s = dict(self.state)
        s["queued"] = self.waiting
        s["idle_s"] = round(time.time() - self.last_used) if s["status"] == "ready" else None
        return s

    def _set(self, **changes) -> None:
        if "status" in changes and changes["status"] != self.state["status"]:
            changes.setdefault("since", time.time())
        self.state.update(changes)
        snap = self.snapshot()
        for fn in self.listeners:
            fn(snap)

    @property
    def ready_model(self) -> str | None:
        return self.state["model"] if self.state["status"] == "ready" else None

    # ---- resource checks ----
    def check_resources(self, model_id: str) -> None:
        """Raise LoadError if the model clearly won't fit next to whatever is running now."""
        spec = registry.MODELS[model_id]
        g = system.gpu()
        if g and g["vram_total_gb"]:
            ours = (self.state["vram_model_gb"] or 0) if self.proc else 0
            free = g["vram_total_gb"] - g["vram_used_gb"] + ours
            if free < spec["est_vram_gb"]:
                raise LoadError(
                    f"Only {free:.1f} GB of GPU memory is free and {spec['name']} needs about "
                    f"{spec['est_vram_gb']:.0f} GB. Something else is using the GPU "
                    f"({g['vram_used_gb'] - ours:.1f} GB in use), such as the qwen-server job or training.")
        avail = psutil.virtual_memory().available / 2**30
        if avail < spec["est_ram_gb"]:
            raise LoadError(f"Only {avail:.1f} GB of RAM is available and {spec['name']} needs about "
                            f"{spec['est_ram_gb']:.0f} GB.")

    # ---- loading ----
    def start_load(self, model_id: str, config: dict | None = None, force: bool = False) -> None:
        """Check resources now (so the caller gets the error), then load in the background."""
        if model_id not in registry.MODELS:
            raise LoadError(f"unknown model {model_id!r}")
        if self.load_task and not self.load_task.done():
            raise LoadError("a model is already loading")
        if not force and self.state["model"] != model_id:
            self.check_resources(model_id)
        self.load_task = asyncio.create_task(self.load(model_id, config, force=True))
        self.load_task.add_done_callback(lambda t: t.cancelled() or t.exception())  # errors are in state

    async def load(self, model_id: str, config: dict | None = None, force: bool = False) -> None:
        config = registry.clean_config(model_id, config or store.load_settings()["model_config"].get(model_id))
        await self._cancel_active()
        async with self._turn():
            await self._load_locked(model_id, config, force)

    @contextlib.asynccontextmanager
    async def _turn(self):
        """Wait for the lock, counting how many are waiting (shown as "queued")."""
        self.waiting += 1
        self._set()
        try:
            await self.lock.acquire()
        finally:
            self.waiting -= 1
        try:
            yield
        finally:
            self.lock.release()
            self._set()

    async def _load_locked(self, model_id: str, config: dict, force: bool) -> None:
        reload_cfg = {k: config[k] for k in registry.reload_keys(model_id)}
        if self.proc and self.state["model"] == model_id and self.state["status"] == "ready" \
                and {k: (self.state["config"] or {}).get(k) for k in reload_cfg} == reload_cfg:
            self._set(config=config)
            return
        if self.proc:
            await self._unload_locked(f"switching to {registry.MODELS[model_id]['name']}")
        if not force:
            self.check_resources(model_id)

        spec = registry.MODELS[model_id]
        before = system.vram_used_gb()
        log = open(LOGS / f"{model_id}.log", "ab")
        log.write(f"\n===== {time.strftime('%F %T')} loading with {json.dumps(config)}\n".encode())
        log.flush()
        self._set(status="loading", model=model_id, config=config, error=None, load_started=time.time(),
                  expected_load_s=self.load_seconds.get(model_id), vram_before_gb=before, vram_model_gb=None,
                  pid=None)
        store.log_event("loading", f"Loading {spec['name']}", model=model_id, config=config)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "server.worker", model_id, json.dumps(config), cwd=str(WEB),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log, env=env,
            limit=4 * 2**20, start_new_session=True)
        log.close()
        self._set(pid=self.proc.pid)
        try:
            msg = await asyncio.wait_for(self._await_ready(), LOAD_TIMEOUT)
        except (asyncio.TimeoutError, LoadError, asyncio.CancelledError) as e:
            err = str(e) or f"loading took longer than {LOAD_TIMEOUT}s"
            await self._stop_process()
            self.proc = None
            self._set(status="error", error=err, pid=None, model=model_id)
            store.log_event("error", f"{spec['name']} failed to load: {err}", model=model_id)
            if isinstance(e, asyncio.CancelledError):
                raise
            raise LoadError(err) from None
        after = system.vram_used_gb()
        used = round(after - before, 2) if after is not None and before is not None else None
        self.load_seconds[model_id] = msg["load_seconds"]
        self.last_used = time.time()
        self.reader = asyncio.create_task(self._read_worker(self.proc))
        self._set(status="ready", vram_model_gb=used, loaded_at=time.time(), load_started=None)
        store.log_event("loaded", f"{spec['name']} ready in {msg['load_seconds']:.0f}s"
                        + (f", using {used:.1f} GB of VRAM" if used is not None else ""),
                        model=model_id, seconds=msg["load_seconds"], vram_gb=used)

    async def _await_ready(self) -> dict:
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                code = await self.proc.wait()
                raise LoadError(f"worker exited during loading (exit code {code}). {self._log_tail()}")
            msg = json.loads(line)
            if msg["event"] == "ready":
                return msg
            if msg["event"] == "error":
                raise LoadError(f"{msg['message']}")

    def _log_tail(self, n: int = 3) -> str:
        path = LOGS / f"{self.state['model']}.log"
        try:
            lines = [ln.strip() for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
            return "Last log lines: " + " | ".join(lines[-n:])
        except OSError:
            return ""

    # ---- the worker's output ----
    async def _read_worker(self, proc) -> None:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = self.pending.get(msg.get("id"))
            if q:
                q.put_nowait(msg)
            elif msg["event"] == "error":
                store.log_event("error", msg["message"], model=self.state["model"])
        # stdout closed: the worker has exited
        code = await proc.wait()
        if proc is self.proc and self.state["status"] not in ("unloading", "idle"):
            name = registry.MODELS[self.state["model"]]["name"]
            err = f"{name} stopped unexpectedly (exit code {code}). {self._log_tail()}"
            self.proc = None
            self._set(status="error", error=err, pid=None, active=None)
            store.log_event("crash", err, model=self.state["model"])
        for q in list(self.pending.values()):
            q.put_nowait({"event": "error", "message": "the model stopped (unloaded or crashed)"})

    async def _send(self, **msg) -> None:
        if self.proc and self.proc.stdin and not self.proc.stdin.is_closing():
            self.proc.stdin.write((json.dumps(msg) + "\n").encode())
            try:
                await self.proc.stdin.drain()
            except (ConnectionResetError, BrokenPipeError):
                pass

    async def _cancel_active(self) -> None:
        if self.state["active"]:
            await self._send(op="cancel", id=self.state["active"])

    # ---- unloading ----
    async def unload(self, reason: str = "requested") -> dict | None:
        await self._cancel_active()
        async with self._turn():
            if self.proc is None:
                if self.state["status"] == "error":
                    self._set(status="idle", model=None, error=None, config=None)
                return self.state["last_unload"]
            return await self._unload_locked(reason)

    async def _stop_process(self) -> str:
        """End the worker: ask, then SIGTERM, then SIGKILL. Returns how it ended."""
        proc = self.proc
        if proc is None or proc.returncode is not None:
            return "already exited"
        how = "shut down cleanly"
        await self._send(op="shutdown")
        try:
            await asyncio.wait_for(proc.wait(), 20)
        except asyncio.TimeoutError:
            how = "terminated"
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 10)
            except asyncio.TimeoutError:
                how = "killed"
                proc.kill()
                await proc.wait()
        # Anything the worker started (it runs in its own process group) goes too.
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):
                child.kill()
        except psutil.Error:
            pass
        return how

    async def _unload_locked(self, reason: str) -> dict:
        model_id = self.state["model"]
        name = registry.MODELS[model_id]["name"]
        before_load = self.state["vram_before_gb"]
        loaded_vram = system.vram_used_gb()
        self._set(status="unloading")
        store.log_event("unloading", f"Unloading {name} ({reason})", model=model_id)
        t0 = time.time()
        how = await self._stop_process()
        if self.reader:
            await asyncio.gather(self.reader, return_exceptions=True)
        self.proc = self.reader = None
        # Check the memory really came back: the driver releases it moments after the process ends.
        now = system.vram_used_gb()
        deadline = time.time() + 20
        while now is not None and before_load is not None and now > before_load + VRAM_SLACK_GB \
                and time.time() < deadline:
            await asyncio.sleep(0.5)
            now = system.vram_used_gb()
        verified = now is None or before_load is None or now <= before_load + VRAM_SLACK_GB
        freed = round(loaded_vram - now, 2) if loaded_vram is not None and now is not None else None
        result = {"model": model_id, "reason": reason, "how": how, "verified": verified, "freed_gb": freed,
                  "vram_now_gb": round(now, 2) if now is not None else None,
                  "seconds": round(time.time() - t0, 1), "t": time.time()}
        msg = (f"{name} unloaded ({how}); freed {freed:.1f} GB of VRAM" if freed is not None
               else f"{name} unloaded ({how})")
        if not verified:
            msg += f", but {now - before_load:.1f} GB more is in use than before it loaded"
        store.log_event("unloaded" if verified else "warning", msg, **result)
        self._set(status="idle", model=None, config=None, pid=None, vram_model_gb=None, active=None,
                  last_unload=result, loaded_at=None)
        return result

    # ---- generation ----
    async def generate(self, model_id: str, messages: list[dict], reasoning: str, temperature: float | None,
                       max_tokens: int | None, slot: str | None = None) -> AsyncIterator[dict]:
        """Load the model if needed, then stream its reply as events:
        status, reasoning/content tokens, then done (with stats) or error.
        slot: keep this conversation's saved state in RAM between turns (llama.cpp models only)."""
        if self.ready_model != model_id:
            name = registry.MODELS[model_id]["name"]
            yield {"type": "status", "status": "loading", "model": model_id,
                   "message": f"Loading {name}…", "expected_s": self.load_seconds.get(model_id)}
            if not (self.load_task and not self.load_task.done() and self.state["model"] == model_id):
                try:
                    self.start_load(model_id)
                except LoadError as e:
                    yield {"type": "error", "message": str(e)}
                    return
            try:
                await asyncio.shield(self.load_task)
            except Exception:
                yield {"type": "error", "message": self.state["error"] or "the model failed to load"}
                return

        if self.lock.locked():
            yield {"type": "status", "status": "queued", "message": "Waiting for the current reply to finish…"}
        async with self._turn():
            if self.ready_model != model_id:
                yield {"type": "error", "message": "the model was unloaded before the reply could start"}
                return
            rid = uuid.uuid4().hex[:12]
            q: asyncio.Queue = asyncio.Queue()
            self.pending[rid] = q
            self._set(active=rid)
            finished = False
            try:
                await self._send(op="generate", id=rid, messages=messages, reasoning=reasoning,
                                 temperature=temperature, max_tokens=max_tokens,
                                 **({"slot": slot} if slot else {}))
                yield {"type": "status", "status": "generating", "model": model_id}
                while True:
                    msg = await q.get()
                    if msg["event"] == "token":
                        yield {"type": msg["kind"], "text": msg["text"]}
                    elif msg["event"] == "context":
                        yield {"type": "context", **{k: msg[k] for k in
                                                     ("prompt_tokens", "budget", "window", "max_tokens", "dropped")}}
                    elif msg["event"] == "done":
                        finished = True
                        stats = msg["stats"]
                        store.record_perf({"t": round(time.time(), 1), "model": model_id, "reasoning": reasoning,
                                           "cancelled": msg["cancelled"], **stats})
                        yield {"type": "done", "stats": stats, "cancelled": msg["cancelled"]}
                        return
                    elif msg["event"] == "error":
                        finished = True
                        yield {"type": "error", "message": msg["message"]}
                        return
            finally:
                if not finished:  # the client went away or we were cancelled: stop the model
                    await self._send(op="cancel", id=rid)
                self.pending.pop(rid, None)
                self.last_used = time.time()
                self._set(active=None)

    async def prepare_slot(self, model_id: str, slot: str, messages: list[dict], reasoning: str) -> None:
        """Have the model read `messages` (the start of a conversation's next prompt) now, while it's free,
        and keep the result under `slot`. Queued in the worker behind anything already sent to it."""
        if self.ready_model == model_id:
            await self._send(op="prepare", slot=slot, messages=messages, reasoning=reasoning)

    async def drop_slot(self, slot: str) -> None:
        """Forget a slot's saved state (if the model holding it is loaded)."""
        await self._send(op="drop_slot", slot=slot)

    async def stop_generation(self) -> bool:
        if self.state["active"]:
            await self._cancel_active()
            return True
        return False

    # ---- lifecycle ----
    async def idle_watch(self) -> None:
        while True:
            await asyncio.sleep(30)
            minutes = store.load_settings()["idle_unload_minutes"]
            if (minutes and self.state["status"] == "ready" and not self.lock.locked()
                    and time.time() - self.last_used > minutes * 60):
                await self.unload(f"unused for {minutes} min")

    async def shutdown(self) -> None:
        if self.load_task and not self.load_task.done():
            self.load_task.cancel()
            await asyncio.gather(self.load_task, return_exceptions=True)
        if self.proc:
            async with self.lock:
                await self._unload_locked("server stopping")
