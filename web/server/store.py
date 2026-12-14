"""Everything the dashboard keeps on disk, as plain JSON under web/data/ (ignored by git and ./remote):

    data/settings.json             startup model, idle unload, per-model config
    data/conversations/<id>.json   saved chats (incognito chats are never written)
    data/perf.jsonl                one line of numbers per reply (no text)
    data/events.jsonl              the activity log: loads, unloads, errors
    data/memory.json, memory_vectors.npz, index/   memory and chat search (see knowledge.py)
"""

import json
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from server import registry

DATA = Path(os.environ.get("DASHBOARD_DATA", Path(__file__).resolve().parents[1] / "data"))
CONVOS = DATA / "conversations"
CONVOS.mkdir(parents=True, exist_ok=True)
_lock = threading.Lock()


def _write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(tmp, path)  # atomic: a crash can't leave half a file


def _append(path: Path, obj) -> None:
    with _lock, path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _tail(path: Path, n: int) -> list[dict]:
    if not path.exists():
        return []
    lines = deque(path.open(), maxlen=n)
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


# ---- settings ----
DEFAULT_SETTINGS = {
    "startup_model": "qwen4-35b-a3b",   # loaded when the server starts (None = nothing)
    "default_model": "qwen4-35b-a3b",   # selected for new chats
    "idle_unload_minutes": 0,           # unload after this long unused (0 = never)
    "save_conversations": True,         # new chats are saved unless made incognito
    "system_prompt": "",
    "helpers_enabled": True,            # run the CPU helper models (embeddings + 2B helper)
    "helper_threads": 6,                # CPU threads they may use (the PC has 8 cores / 16 threads)
    "memory_enabled": True,             # learn facts from saved chats and use the relevant ones
    "smart_titles": True,               # the helper names new chats
    "deskbot_personality": "",          # your personality points for every desk robot (Admin > Robots)
    "model_config": {},                 # model_id -> config values (see registry.py)
}


def load_settings() -> dict:
    path = DATA / "settings.json"
    s = json.loads(path.read_text()) if path.exists() else {}
    out = {**DEFAULT_SETTINGS, **s}
    out["model_config"] = {m: registry.clean_config(m, out["model_config"].get(m)) for m in registry.MODELS}
    for key in ("startup_model", "default_model"):
        if out[key] not in registry.MODELS:
            out[key] = None if key == "startup_model" else next(iter(registry.MODELS))
    return out


def save_settings(s: dict) -> dict:
    with _lock:
        _write_json(DATA / "settings.json", s)
    return load_settings()


# ---- conversations ----
def _convo_path(cid: str) -> Path:
    return CONVOS / f"{Path(cid).name}.json"


def new_conversation(model_id: str) -> dict:
    now = time.time()
    return {"id": time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6], "title": "", "model": model_id,
            "created": now, "updated": now, "messages": []}


def get_conversation(cid: str) -> dict | None:
    p = _convo_path(cid)
    return json.loads(p.read_text()) if p.exists() else None


def save_conversation(c: dict) -> None:
    c["updated"] = time.time()
    if not c.get("title"):
        first = next((m["content"] for m in c["messages"] if m["role"] == "user"), "New chat")
        first = " ".join(first.split())
        c["title"] = first[:60] + ("…" if len(first) > 60 else "")
        c["title_source"] = "message"   # a placeholder until the helper (or you) names it
    with _lock:
        _write_json(_convo_path(c["id"]), c)


def list_conversations() -> list[dict]:
    items = []
    for p in CONVOS.glob("*.json"):
        try:
            c = json.loads(p.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        items.append({"id": c["id"], "title": c.get("title") or "New chat", "model": c.get("model"),
                      "updated": c.get("updated", 0), "messages": len(c.get("messages", []))})
    return sorted(items, key=lambda c: -c["updated"])


def rename_conversation(cid: str, title: str) -> bool:
    c = get_conversation(cid)
    if not c:
        return False
    c["title"] = title.strip()[:120] or c["title"]
    c["title_source"] = "user"
    with _lock:
        _write_json(_convo_path(cid), c)
    return True


def delete_conversation(cid: str) -> bool:
    p = _convo_path(cid)
    if p.exists():
        p.unlink()
        return True
    return False


# ---- performance and activity log ----
def record_perf(entry: dict) -> None:
    _append(DATA / "perf.jsonl", entry)


def perf(n: int = 500) -> list[dict]:
    return _tail(DATA / "perf.jsonl", n)


_events: deque = deque(_tail(DATA / "events.jsonl", 200), maxlen=200)


def log_event(kind: str, message: str, **extra) -> dict:
    e = {"t": round(time.time(), 1), "kind": kind, "message": message, **extra}
    _events.append(e)
    _append(DATA / "events.jsonl", e)
    print(f"[{time.strftime('%H:%M:%S')}] {kind}: {message}", flush=True)
    return e


def events() -> list[dict]:
    return list(_events)


def update_conversation(cid: str, **fields) -> bool:
    """Change some of a chat's fields without moving it to the top of the list."""
    with _lock:
        c = get_conversation(cid)
        if not c:
            return False
        c.update(fields)
        _write_json(_convo_path(cid), c)
    return True


# ---- the clock, for prompts ----
# The time goes on the newest message, never in the system prompt: llama.cpp reuses its work on the
# longest unchanged start of the prompt, and a clock near the top would change it every minute and
# force the whole conversation to be read again.
def now_text() -> str:
    from datetime import datetime
    return datetime.now().strftime("%A %d %B %Y, %H:%M")
