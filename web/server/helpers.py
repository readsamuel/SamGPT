"""Runs the CPU helper process (aux_worker.py) next to the main model and hands it jobs.

- It's hidden from the GPU (CUDA_VISIBLE_DEVICES=""), so it never competes for VRAM.
- Quick jobs that a reply waits for (embedding the user's message) run straight away.
- Background jobs (titles, memory, search indexing) wait until the main model isn't
  generating: the main model's experts also run on the CPU, and sharing the cores would
  slow the reply down.
- If the process dies it's restarted, with a growing delay if it keeps failing.
"""

import asyncio
import contextlib
import json
import os
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path

from server import store, system

WEB = Path(__file__).resolve().parents[1]
LOGS = store.DATA / "logs"
MODELS = [
    {"role": "Embeddings", "name": "Qwen3-Embedding 0.6B", "quant": "Q8_0", "size_gb": 0.6,
     "does": "Search across chats by meaning; picks the memories relevant to each message"},
    {"role": "Helper", "name": "Qwen3.5 2B", "quant": "Q4_K_M", "size_gb": 1.2,
     "does": "Writes chat titles; picks out facts worth remembering"},
]


class HelperError(Exception):
    pass


class Helpers:
    def __init__(self, is_busy: Callable[[], bool]):
        self.is_busy = is_busy                 # True while the main model is generating
        self.proc: asyncio.subprocess.Process | None = None
        self.pending: dict[str, asyncio.Future] = {}
        self.reader: asyncio.Task | None = None
        self.runner: asyncio.Task | None = None
        self.jobs: asyncio.Queue = asyncio.Queue()
        self.lock = asyncio.Lock()            # one job at a time
        self.listeners: list = []
        self.wanted = False
        self.failures = 0
        self.state = {"status": "stopped", "pid": None, "error": None, "load_seconds": None, "since": time.time(),
                      "threads": None, "queued": 0, "running": None,
                      "stats": {"embed": {"count": 0, "seconds": 0.0}, "complete": {"count": 0, "seconds": 0.0,
                                                                                   "tokens": 0}},
                      "last_job": None}

    # ---- state ----
    def snapshot(self) -> dict:
        s = json.loads(json.dumps(self.state))
        s["queued"] = self.jobs.qsize()
        s["models"] = MODELS
        s["process"] = system.process(self.state["pid"]) if self.state["pid"] else None
        return s

    def _set(self, **changes) -> None:
        self.state.update(changes)
        for fn in self.listeners:
            fn(self.snapshot())

    @property
    def ready(self) -> bool:
        return self.state["status"] == "ready"

    # ---- process ----
    async def start(self, threads: int = 6) -> None:
        self.wanted = True
        if self.proc:
            return
        self._set(status="loading", error=None, threads=threads)
        log = open(LOGS / "helpers.log", "ab")
        log.write(f"\n===== {time.strftime('%F %T')} starting (threads={threads})\n".encode())
        log.flush()
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": ""}
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "server.aux_worker", json.dumps({"threads": threads}), cwd=str(WEB),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=log, env=env,
            limit=16 * 2**20, start_new_session=True)
        log.close()
        self._set(pid=self.proc.pid)
        try:
            while True:
                line = await asyncio.wait_for(self.proc.stdout.readline(), 300)
                if not line:
                    raise HelperError(f"exited while loading (code {await self.proc.wait()}); see data/logs/helpers.log")
                msg = json.loads(line)
                if msg["event"] == "ready":
                    break
                if msg["event"] == "error":
                    raise HelperError(msg["message"])
        except (HelperError, asyncio.TimeoutError) as e:
            await self._kill()
            self.failures += 1
            self._set(status="error", error=str(e) or "took too long to load", pid=None)
            store.log_event("error", f"CPU helpers failed to start: {e}")
            self._retry_later(threads)
            return
        self.failures = 0
        self.reader = asyncio.create_task(self._read(self.proc))
        self.runner = self.runner if self.runner and not self.runner.done() else asyncio.create_task(self._run())
        self._set(status="ready", load_seconds=msg["load_seconds"], since=time.time())
        store.log_event("loaded", f"CPU helpers ready in {msg['load_seconds']:.0f}s (embeddings + helper, "
                                  f"{threads} threads, no VRAM)")

    def _retry_later(self, threads: int) -> None:
        if not self.wanted or self.failures > 5:
            return
        delay = min(300, 5 * 2 ** self.failures)

        async def later():
            await asyncio.sleep(delay)
            if self.wanted and not self.proc:
                await self.start(threads)
        asyncio.create_task(later())

    async def _read(self, proc) -> None:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            msg = json.loads(line)
            fut = self.pending.pop(msg.get("id"), None)
            if fut and not fut.done():
                if msg["event"] == "error":
                    fut.set_exception(HelperError(msg["message"]))
                else:
                    fut.set_result(msg)
        code = await proc.wait()
        if proc is self.proc:  # it died: fail what's waiting and start again
            self.proc = None
            for fut in self.pending.values():
                if not fut.done():
                    fut.set_exception(HelperError("the helper process stopped"))
            self.pending.clear()
            self.failures += 1
            self._set(status="error", error=f"stopped unexpectedly (exit code {code})", pid=None)
            store.log_event("crash", f"CPU helpers stopped unexpectedly (exit code {code}); restarting")
            self._retry_later(self.state["threads"] or 6)

    async def stop(self, reason: str = "stopped") -> None:
        self.wanted = False
        if not self.proc:
            self._set(status="stopped")
            return
        async with self.lock:
            await self._kill()
        self._set(status="stopped", pid=None)
        store.log_event("unloaded", f"CPU helpers stopped ({reason})")

    async def _kill(self) -> None:
        proc, self.proc = self.proc, None
        if not proc:
            return
        if proc.returncode is None:
            with contextlib.suppress(Exception):
                proc.stdin.write(b'{"op": "shutdown"}\n')
                await proc.stdin.drain()
            try:
                await asyncio.wait_for(proc.wait(), 10)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        if self.reader:
            self.reader.cancel()

    # ---- jobs ----
    async def _call(self, op: str, **job) -> dict:
        if not self.ready or not self.proc:
            raise HelperError("the CPU helpers aren't running")
        async with self.lock:
            jid = uuid.uuid4().hex[:8]
            fut = asyncio.get_running_loop().create_future()
            self.pending[jid] = fut
            self.proc.stdin.write((json.dumps({"op": op, "id": jid, **job}) + "\n").encode())
            await self.proc.stdin.drain()
            result = await asyncio.wait_for(fut, 120)
        st = self.state["stats"][op]
        st["count"] += 1
        st["seconds"] = round(st["seconds"] + result["seconds"], 3)
        if op == "complete":
            st["tokens"] += result.get("tokens", 0)
        self.state["last_job"] = {"op": op, "seconds": result["seconds"], "t": time.time()}
        return result

    async def embed(self, texts: list[str], query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        return (await self._call("embed", texts=texts, query=query))["vectors"]

    async def complete(self, prompt: str, system: str | None = None, max_tokens: int = 200,
                       temperature: float = 0.2, examples: list[tuple[str, str]] | None = None) -> str:
        return (await self._call("complete", prompt=prompt, system=system, max_tokens=max_tokens,
                                 temperature=temperature, examples=examples or []))["text"]

    def background(self, label: str, fn: Callable[[], Awaitable]) -> None:
        """Run fn later, when the main model is free. Jobs run one at a time, in order."""
        if not self.wanted:
            return
        self.jobs.put_nowait((label, fn))
        self._set()

    async def _run(self) -> None:
        while True:
            label, fn = await self.jobs.get()
            while self.is_busy() or not self.ready:   # wait for the reply to finish (and for us to be up)
                await asyncio.sleep(0.5)
            self._set(running=label)
            try:
                await fn()
            except Exception as e:
                store.log_event("warning", f"Helper job '{label}' failed: {e}")
            finally:
                self._set(running=None)
