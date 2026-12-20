"""Shutting the PC down from the dashboard.

The server runs inside WSL, as a normal user, and Windows' own shutdown.exe can be run from there:
`shutdown /s /t N` schedules it and `shutdown /a` cancels it while the countdown runs. Windows then
stops WSL (and this server with it) as it shuts down.

The countdown gives anyone with the dashboard open a chance to cancel. A few seconds before the end
the model is unloaded, so the GPU's work stops cleanly rather than being cut off by the power going.
"""

import asyncio
import time

SHUTDOWN_EXE = "/mnt/c/Windows/System32/shutdown.exe"
COUNTDOWN_S = 20
UNLOAD_BEFORE_S = 6     # unload the model this long before the end


class PowerError(Exception):
    pass


class Power:
    def __init__(self, *, manager, helpers, publish, log):
        self.manager, self.helpers, self.publish, self.log = manager, helpers, publish, log
        self.at: float | None = None          # when Windows will shut down, if a shutdown is pending
        self.task: asyncio.Task | None = None
        self.winding = False                  # the model is being (or has been) unloaded for it
        self.had_model: str | None = None     # the model that was loaded then, to load again if cancelled
        self.had_helpers = False

    def snapshot(self) -> dict:
        pending = self.at is not None
        return {"pending": pending, "at": self.at,
                "seconds_left": max(0, round(self.at - time.time())) if pending else None}

    def _changed(self) -> None:
        self.publish({"type": "power", "power": self.snapshot()})

    async def _run(self, *args: str) -> tuple[int, str]:
        try:
            proc = await asyncio.create_subprocess_exec(SHUTDOWN_EXE, *args, stdout=asyncio.subprocess.PIPE,
                                                        stderr=asyncio.subprocess.STDOUT)
        except OSError as e:
            raise PowerError(f"couldn't run Windows' shutdown command: {e}") from None
        out, _ = await asyncio.wait_for(proc.communicate(), 15)
        return proc.returncode, out.decode(errors="replace").strip()

    async def shutdown(self) -> dict:
        if self.at is not None:
            return self.snapshot()
        code, out = await self._run("/s", "/t", str(COUNTDOWN_S), "/c", "Shutting down from the SamGPT dashboard")
        if code != 0:
            raise PowerError(out or f"shutdown.exe failed (exit code {code})")
        self.at = time.time() + COUNTDOWN_S
        self.log("power", f"PC shutdown started from the dashboard ({COUNTDOWN_S} s to cancel)")
        self.task = asyncio.create_task(self._wind_down())
        self._changed()
        return self.snapshot()

    async def _wind_down(self) -> None:
        await asyncio.sleep(COUNTDOWN_S - UNLOAD_BEFORE_S)
        if self.at is None:
            return
        self.winding = True
        self.had_model = self.manager.state["model"] if self.manager.proc else None
        self.had_helpers = bool(self.helpers.state.get("pid"))
        self.log("power", "Unloading the model before the PC shuts down")
        try:
            await self.helpers.stop("the PC is shutting down")
        except Exception:
            pass
        try:
            await self.manager.unload("the PC is shutting down")
        except Exception:
            pass

    async def cancel(self) -> dict:
        if self.at is None:
            return self.snapshot()
        code, out = await self._run("/a")
        # 1116: no shutdown in progress (cancelled on the PC itself, say): nothing left to stop either way
        if code != 0 and "1116" not in out:
            raise PowerError(out or f"couldn't cancel the shutdown (exit code {code})")
        late = {"model": self.had_model, "helpers": self.had_helpers} if self.winding else None
        if self.task and not late:
            self.task.cancel()
        elif self.task:   # let the unload finish rather than cut it off half-way; the caller loads it again
            await asyncio.gather(self.task, return_exceptions=True)
        self.at, self.task, self.winding = None, None, False
        self.log("power", "PC shutdown cancelled from the dashboard")
        self._changed()
        return {**self.snapshot(), "unloaded": late}
