"""Where the agent's tools run: a bubblewrap (bwrap) sandbox, enforced by the kernel, not by the prompt.

Every command gets its own private mount, process, network, IPC and user namespaces:
- the system (/usr) and Python's venv are mounted read-only; nothing else from the PC exists inside
  (no home folder, no /mnt Windows drives, no /run, no other processes);
- no network at all, so it can't reach the dashboard's own API or the internet either;
- a seccomp filter refuses VM sockets (how WSL reaches Windows) and io_uring;
- time, memory and file-size limits, and the whole process tree dies with the command.

Two levels, chosen by the server from the model, never by the model or the request:
- "workspace": the agent workspace (web/data/agent/workspace) is writable at /work;
- "read-only":  /work is mounted read-only. Abliterated models always get this. The only writable
  places are /scratch and /tmp, which live in RAM (/dev/shm and tmpfs) and are deleted when the task
  ends, so nothing on disk can change.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import struct
import time
from pathlib import Path

from server import store

WORKSPACE = store.DATA / "agent" / "workspace"
WORKSPACE.mkdir(parents=True, exist_ok=True)
SCRATCH_ROOT = Path("/dev/shm/samgpt-agent")
VENV = Path(__file__).resolve().parents[2] / ".venv"

TIMEOUT_S = 60
MEMORY_BYTES = 4 * 1024 ** 3
FILE_BYTES = 64 * 1024 ** 2
SCRATCH_LIMIT = 512 * 1024 ** 2
OUTPUT_CHARS = 20_000


def _seccomp_program() -> bytes:
    """A tiny classic-BPF seccomp filter (x86-64): refuse socket(AF_VSOCK, ...), io_uring_setup and the
    x32 syscall ABI with EPERM; kill anything that isn't x86-64; allow the rest."""
    LD, JEQ, JGE, RET = 0x20, 0x15, 0x35, 0x06
    ALLOW, ERRNO_EPERM, KILL = 0x7FFF0000, 0x00050001, 0x80000000
    prog = [
        (LD, 0, 0, 4),                 # 0: A = arch
        (JEQ, 1, 0, 0xC000003E),       # 1: x86-64? -> 3
        (RET, 0, 0, KILL),             # 2
        (LD, 0, 0, 0),                 # 3: A = syscall number
        (JGE, 5, 0, 0x40000000),       # 4: x32 ABI -> EPERM
        (JEQ, 1, 0, 41),               # 5: socket -> 7
        (JEQ, 3, 2, 425),              # 6: io_uring_setup -> EPERM, else ALLOW
        (LD, 0, 0, 16),                # 7: A = args[0] (address family)
        (JEQ, 1, 0, 40),               # 8: AF_VSOCK -> EPERM
        (RET, 0, 0, ALLOW),            # 9
        (RET, 0, 0, ERRNO_EPERM),      # 10
    ]
    return b"".join(struct.pack("<HBBI", *ins) for ins in prog)


SECCOMP = _seccomp_program()


def scratch_dir(run_id: str) -> Path:
    d = SCRATCH_ROOT / Path(run_id).name
    d.mkdir(parents=True, exist_ok=True)
    return d


def drop_scratch(run_id: str) -> None:
    shutil.rmtree(SCRATCH_ROOT / Path(run_id).name, ignore_errors=True)


def clean_stale() -> None:
    """Scratch left behind by a crash: it's RAM, so give it back."""
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


def _size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def bwrap_args(mode: str, scratch: Path, seccomp_fd: int) -> list[str]:
    args = [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--setenv", "PATH", "/opt/venv/bin:/usr/bin:/bin",
        "--setenv", "HOME", "/scratch", "--setenv", "LANG", "C.UTF-8", "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
        "--setenv", "MPLBACKEND", "Agg", "--setenv", "MPLCONFIGDIR", "/tmp",
        "--hostname", "sandbox",
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/sbin", "/sbin",
    ]
    for etc in ("/etc/alternatives", "/etc/ld.so.cache", "/etc/ssl", "/etc/localtime"):
        if os.path.exists(etc):
            args += ["--ro-bind", etc, etc]
    if VENV.exists():
        args += ["--ro-bind", str(VENV), "/opt/venv"]
    args += [
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--bind", str(scratch), "/scratch",
        ("--bind" if mode == "workspace" else "--ro-bind"), str(WORKSPACE), "/work",
        "--chdir", "/work" if mode == "workspace" else "/scratch",
        "--seccomp", str(seccomp_fd),
    ]
    return args


async def run(mode: str, run_id: str, argv: list[str], stdin: str | None = None,
              timeout: int = TIMEOUT_S) -> dict:
    """Run argv inside the sandbox. Returns {exit_code, output, seconds, timed_out, truncated}."""
    if mode not in ("workspace", "read-only"):
        raise ValueError(f"unknown sandbox mode {mode!r}")
    scratch = scratch_dir(run_id)
    fd = os.memfd_create("seccomp")
    os.write(fd, SECCOMP)
    os.lseek(fd, 0, os.SEEK_SET)
    limits = ["prlimit", f"--as={MEMORY_BYTES}", f"--fsize={FILE_BYTES}", f"--cpu={timeout + 5}", "--core=0", "--"]
    started = time.time()
    try:
        proc = await asyncio.create_subprocess_exec(
            *limits, *bwrap_args(mode, scratch, fd), *argv,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            pass_fds=(fd,), start_new_session=True)
    finally:
        os.close(fd)
    timed_out = False
    try:
        out, _ = await asyncio.wait_for(proc.communicate(stdin.encode() if stdin is not None else None), timeout)
    except asyncio.TimeoutError:
        timed_out = True
        proc.kill()
        out, _ = await proc.communicate()
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise
    text = out.decode(errors="replace")
    truncated = len(text) > OUTPUT_CHARS
    if truncated:
        text = text[:OUTPUT_CHARS // 2] + "\n…[output cut]…\n" + text[-OUTPUT_CHARS // 2:]
    note = ""
    if _size(scratch) > SCRATCH_LIMIT:  # RAM is precious: don't let scratch grow without bound
        shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        note = f"\n[/scratch went over {SCRATCH_LIMIT // 1024 ** 2} MB and was emptied]"
    return {"exit_code": proc.returncode, "output": text + note, "seconds": round(time.time() - started, 2),
            "timed_out": timed_out, "truncated": truncated}


# ---- the workspace, for the page (the person, not the model) ----
def list_workspace() -> list[dict]:
    out = []
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in sorted(files):
            p = Path(root) / f
            try:
                st = p.lstat()
            except OSError:
                continue
            out.append({"path": str(p.relative_to(WORKSPACE)), "size": st.st_size, "modified": st.st_mtime})
        if len(out) > 500:
            break
    return out


def workspace_path(rel: str) -> Path:
    p = (WORKSPACE / rel).resolve()
    if p != WORKSPACE.resolve() and WORKSPACE.resolve() not in p.parents:
        raise ValueError("outside the workspace")
    return p
