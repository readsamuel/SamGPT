"""Roundtable mode: a few personas, all played by the loaded model, take turns on one task and hand
work to each other. Turns run one at a time through the manager like any chat reply, so this needs
no extra GPU memory: each persona is just a different system prompt over a shared transcript."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path
from typing import AsyncIterator

from server import store

ROUNDS = store.DATA / "roundtables"
ROUNDS.mkdir(parents=True, exist_ok=True)
PERSONAS_FILE = store.DATA / "personas.json"

MAX_SEATS = 6
TURN_TOKENS = {"off": 700, "on": 2600}      # per normal turn, without / with reasoning
FINAL_TOKENS = {"off": 1800, "on": 4000}    # the closing turn writes the whole answer

PRESETS: list[dict] = [
    {"id": "lead", "name": "Lead", "role": "Chairs the table", "icon": "Crown", "color": "#50e3c2",
     "prompt": "You chair the discussion. Break the task into steps, give each step to the best-placed person, "
               "keep the group focused and pull the results together. You usually write the final answer."},
    {"id": "researcher", "name": "Researcher", "role": "Gathers the facts", "icon": "Microscope", "color": "#3291ff",
     "prompt": "You bring the facts: background, definitions, numbers, prior work and where the uncertainty is. "
               "Say clearly what's well established and what you're unsure of. You can't browse the web, so work "
               "from what you know."},
    {"id": "engineer", "name": "Engineer", "role": "Builds the solution", "icon": "CodeXml", "color": "#8b5cf6",
     "prompt": "You turn ideas into something that works: concrete designs, steps, code or calculations. Prefer "
               "simple, working solutions and show the key details."},
    {"id": "critic", "name": "Critic", "role": "Finds the flaws", "icon": "ShieldAlert", "color": "#e5484d",
     "prompt": "You look for what's wrong: mistakes, missing cases, risks, weak reasoning and things that won't "
               "work in practice. Be specific and constructive: say what should change."},
    {"id": "designer", "name": "Designer", "role": "Thinks about people", "icon": "Palette", "color": "#ff7ab2",
     "prompt": "You think about the people who will use or read the result: clarity, ease of use, look and feel, "
               "and what would make it a pleasure rather than a chore."},
    {"id": "visionary", "name": "Visionary", "role": "Big ideas", "icon": "Lightbulb", "color": "#f5a524",
     "prompt": "You stretch the thinking: bold alternatives, unexpected angles and what this could become. Keep "
               "ideas tied to the task, and say which one you'd actually back."},
    {"id": "planner", "name": "Planner", "role": "Plans and priorities", "icon": "ClipboardList", "color": "#45a557",
     "prompt": "You turn the discussion into a plan: steps, order, effort, priorities and what to do first. Cut "
               "scope where it helps."},
    {"id": "advocate", "name": "Devil's Advocate", "role": "Argues the other side", "icon": "Swords",
     "color": "#ff8a4c",
     "prompt": "You argue against whatever the group is leaning towards, to test it. Make the strongest case for "
               "the other side, then say honestly whether it changed your mind."},
    {"id": "teacher", "name": "Teacher", "role": "Explains simply", "icon": "GraduationCap", "color": "#7cb7ff",
     "prompt": "You make things understandable: plain words, good examples and analogies. Point out where the "
               "group is using jargon or skipping steps."},
    {"id": "analyst", "name": "Analyst", "role": "Numbers and trade-offs", "icon": "ChartColumn", "color": "#c4a7ff",
     "prompt": "You weigh options with numbers: estimates, costs, trade-offs and rough calculations. Show your "
               "working briefly and state your assumptions."},
    {"id": "writer", "name": "Writer", "role": "Words and story", "icon": "Feather", "color": "#ffcb6b",
     "prompt": "You care about the words: structure, tone and a clear story. Draft or tighten text when the group "
               "needs it."},
    {"id": "ethicist", "name": "Ethicist", "role": "Fairness and harm", "icon": "Scale", "color": "#62c073",
     "prompt": "You consider who could be affected and how: fairness, privacy, safety and honesty. Flag real "
               "concerns, not box-ticking."},
]
PRESET_IDS = {p["id"] for p in PRESETS}
_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


# ---- personas ----
def clean_persona(p: dict) -> dict:
    """A persona from the page, trimmed to sane sizes (it goes straight into a system prompt)."""
    name = " ".join(str(p.get("name", "")).split())[:40] or "Persona"
    return {
        "id": str(p.get("id") or "")[:40] or "c-" + uuid.uuid4().hex[:10],
        "name": name,
        "role": " ".join(str(p.get("role", "")).split())[:60],
        "icon": str(p.get("icon") or "UserRound")[:30],
        "color": p["color"] if _COLOR.match(str(p.get("color", ""))) else "#3291ff",
        "prompt": str(p.get("prompt", "")).strip()[:1500],
    }


def custom_personas() -> list[dict]:
    try:
        return json.loads(PERSONAS_FILE.read_text())
    except (FileNotFoundError, ValueError):
        return []


def all_personas() -> list[dict]:
    return [{**p, "builtin": True} for p in PRESETS] + [{**p, "builtin": False} for p in custom_personas()]


def save_persona(p: dict) -> dict:
    p = clean_persona(p)
    if p["id"] in PRESET_IDS:  # editing a preset saves your own copy
        p["id"] = "c-" + uuid.uuid4().hex[:10]
    mine = [x for x in custom_personas() if x["id"] != p["id"]]
    existing = next((i for i, x in enumerate(custom_personas()) if x["id"] == p["id"]), None)
    if existing is None:
        mine.append(p)
    else:
        mine.insert(existing, p)
    store._write_json(PERSONAS_FILE, mine)
    return {**p, "builtin": False}


def delete_persona(pid: str) -> bool:
    mine = custom_personas()
    keep = [x for x in mine if x["id"] != pid]
    if len(keep) == len(mine):
        return False
    store._write_json(PERSONAS_FILE, keep)
    return True


# ---- reading a turn ----
# "→ @Critic: check the maths" on its own line hands the work on; "FINAL:" starts the answer
HANDOFF = re.compile(r"^[ \t*_>]*(?:→|->|=>|➡️?)\s*\**@?([^:\n*]{1,40}?)\**\s*:\s*(.+?)\s*$", re.M)
FINAL = re.compile(r"^[ \t*_#>]*FINAL(?:\s+ANSWER)?\s*\**\s*:\s*\**", re.M | re.I)


def find_seat(raw: str, seats: list[dict]) -> int | None:
    want = raw.strip().strip("@*_ ").lower()
    if not want:
        return None
    names = [s["name"].lower() for s in seats]
    for test in (lambda n: n == want, lambda n: n.startswith(want) or want.startswith(n),
                 lambda n: n in want or want in n):
        for i, n in enumerate(names):
            if test(n):
                return i
    return None


def split_reply(text: str) -> tuple[str, dict | None, str | None]:
    """A turn's text -> (what was said, handoff {name, task} or None, final answer or None)."""
    fm = FINAL.search(text)
    if fm:
        return text[:fm.start()].strip(), None, text[fm.end():].strip()
    matches = list(HANDOFF.finditer(text))
    if not matches:
        return text.strip(), None, None
    m = matches[-1]
    body = (text[:m.start()] + text[m.end():]).strip()
    return body, {"name": m.group(1).strip(), "task": m.group(2).strip().strip("*_ ")}, None


def next_speaker(text_tail: str, handoff: dict | None, seats: list[dict], me: int, spoken: set[int]) -> tuple[int, bool]:
    """Who goes next: whoever was handed the work, else someone named, else the next who hasn't spoken."""
    if handoff:
        i = find_seat(handoff["name"], seats)
        if i is not None and i != me:
            return i, False
    for i, s in enumerate(seats):
        if i != me and re.search(r"@" + re.escape(s["name"]), text_tail, re.I):
            return i, True
    n = len(seats)
    for k in range(1, n):
        if (me + k) % n not in spoken:
            return (me + k) % n, True
    return (me + 1) % n, True


# ---- the prompt for one turn ----
def build_prompt(identity: str, seats: list[dict], me: int, task: str, log: list[dict], *,
                 last: bool, handoff: dict | None) -> list[dict]:
    p = seats[me]
    table = "\n".join(f"- {s['name']}: {s['role'] or 'team member'}" + (" (you)" if i == me else "")
                      for i, s in enumerate(seats))
    system = (
        f"{identity}\n\n"
        "You are taking part in a roundtable: a small team of personas, all played by you, working together on a "
        f"task from the user. Right now you speak only as **{p['name']}** ({p['role'] or 'team member'}).\n\n"
        f"Your character: {p['prompt'] or 'Contribute whatever the team needs most.'}\n\n"
        f"The table:\n{table}\n\n"
        "How the roundtable works:\n"
        f"- Write only {p['name']}'s next contribution. Don't write lines for anyone else, and don't start with "
        "your own name.\n"
        "- Keep it short and useful: usually under 150 words. Add something new; don't repeat or summarise what "
        "others already said. Respond to people by name.\n"
        "- End by handing the work on: your last line must be exactly `→ @Name: what you need from them`, naming "
        "one other person at the table who is best placed for the next step.\n"
        "- Once everyone has contributed and the team has a solid answer, finish instead with a line `FINAL:` "
        "followed by the complete answer for the user, written to stand on its own."
    )
    if last:
        system += ("\n\nThis is the last turn. Don't hand over: write `FINAL:` and then the team's complete, "
                   "polished answer for the user, drawing on the whole discussion.")

    msgs: list[dict] = [{"role": "user", "content": f"The user's task for the table:\n\n{task}"}]
    for e in log:
        if e["kind"] == "user":
            role, content = "user", f"**The user** (joining the discussion): {e['text']}"
        elif e["speaker"] == p["id"]:
            role, content = "assistant", e["content"] or "(no reply)"
        else:
            who = next((s for s in seats if s["id"] == e["speaker"]), None)
            name, r = (who["name"], who["role"]) if who else (e.get("speaker_name", "Someone"), "")
            role, content = "user", f"**{name}**{f' ({r})' if r else ''}: {e['content'] or '(said nothing)'}"
        if msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + content
        else:
            msgs.append({"role": role, "content": content})

    cue = f"Your turn, {p['name']}."
    if handoff and handoff.get("task"):
        frm = next((s["name"] for s in seats if s["id"] == handoff["from"]), "Someone")
        t = handoff["task"].rstrip()
        cue += f" {frm} handed this to you: {t}" + ("" if t[-1:] in ".?!" else ".")
    cue += (" This is the last turn: write FINAL: and the complete answer." if last
            else " Remember to end with → @Name: and what you need from them.")
    if msgs[-1]["role"] == "user":
        msgs[-1]["content"] += "\n\n" + cue
    else:
        msgs.append({"role": "user", "content": cue})
    return [{"role": "system", "content": system}] + msgs


# ---- live runs ----
class Runs:
    """Runs in progress, so the page can add a message or stop one between turns."""

    def __init__(self) -> None:
        self.inbox: dict[str, list[str]] = {}
        self.stopping: set[str] = set()
        self.generating: set[str] = set()

    def live(self, rid: str) -> bool:
        return rid in self.inbox


runs = Runs()


async def run(manager, *, rid: str, model_id: str, identity: str, seats: list[dict], task: str, max_turns: int,
              reasoning: str, temperature: float | None, save: bool) -> AsyncIterator[dict]:
    """Play the roundtable, yielding events for the page: start, turn, tokens, handoff, user, final, end."""
    runs.inbox[rid] = []
    log: list[dict] = []
    final: dict | None = None
    reason = "turns"
    started = time.time()
    think = "off" if reasoning == "off" else "on"
    record = {"id": rid, "title": " ".join(task.split())[:80], "task": task, "model": model_id,
              "seats": seats, "reasoning": reasoning, "max_turns": max_turns, "created": started}
    try:
        yield {"type": "start", "run_id": rid, "model": model_id, "saved": save}
        speaker, handoff, spoken = 0, None, set()
        for turn in range(max_turns):
            while runs.inbox[rid]:
                text = runs.inbox[rid].pop(0)
                log.append({"kind": "user", "text": text, "t": time.time()})
                yield {"type": "user", "text": text}
            if rid in runs.stopping:
                reason = "stopped"
                break
            last = turn == max_turns - 1
            me = seats[speaker]
            yield {"type": "turn", "index": turn, "speaker": me["id"], "last": last,
                   "from": handoff["from"] if handoff else None, "task": handoff["task"] if handoff else None}
            prompt = build_prompt(identity, seats, speaker, task, log, last=last, handoff=handoff)
            text, thinking, stats, cancelled, failed = [], [], None, False, False
            runs.generating.add(rid)
            try:
                async for ev in manager.generate(model_id, prompt, reasoning, temperature,
                                                 (FINAL_TOKENS if last else TURN_TOKENS)[think]):
                    if ev["type"] == "content":
                        text.append(ev["text"])
                    elif ev["type"] == "reasoning":
                        thinking.append(ev["text"])
                    elif ev["type"] == "done":
                        stats, cancelled = ev["stats"], ev["cancelled"]
                    elif ev["type"] == "error":
                        failed = True
                    yield ev
            finally:
                runs.generating.discard(rid)
                raw = "".join(text).strip()
                if raw or thinking:
                    log.append({"kind": "turn", "speaker": me["id"], "speaker_name": me["name"], "content": raw,
                                "reasoning": "".join(thinking).strip(), "stats": stats, "t": time.time(),
                                "from": handoff["from"] if handoff else None,
                                "task": handoff["task"] if handoff else None})
            spoken.add(speaker)
            if failed:
                reason = "error"
                break
            if cancelled or rid in runs.stopping:
                reason = "stopped"
                break
            body, ho, fin = split_reply(raw)
            if fin is not None and (len(spoken) >= len(seats) or turn + 1 >= len(seats) or last):
                final = {"speaker": me["id"], "text": fin}
            elif last:  # asked for FINAL but didn't write the marker: take the turn as the answer
                final = {"speaker": me["id"], "text": body or raw}
            if final:
                log[-1]["final"] = True
                yield {"type": "final", **final}
                reason = "final"
                break
            nxt, auto = next_speaker(raw[-400:], ho, seats, speaker, spoken)
            task_on = (ho or {}).get("task", "")
            if turn + 1 == max_turns - 1 and speaker != 0:  # the chair (top seat) closes the table
                nxt, auto, task_on = 0, True, "Wrap up: write the team's final answer."
            handoff = {"from": me["id"], "to": seats[nxt]["id"], "task": task_on}
            log[-1]["to"] = handoff["to"]
            log[-1]["handoff"] = handoff["task"]
            yield {"type": "handoff", **handoff, "auto": auto}
            speaker = nxt
        yield {"type": "end", "reason": reason}
    except (asyncio.CancelledError, GeneratorExit):  # the page went away
        reason = "closed"
        raise
    finally:
        runs.inbox.pop(rid, None)
        runs.stopping.discard(rid)
        if save and log:
            store._write_json(ROUNDS / f"{rid}.json", {**record, "log": log, "final": final, "reason": reason,
                                                        "updated": time.time()})
        store.log_event("roundtable", f"Roundtable finished after {sum(e['kind'] == 'turn' for e in log)} turns "
                                      f"({reason})", model=model_id)


# ---- saved runs ----
def _path(rid: str) -> Path:
    return ROUNDS / f"{Path(rid).name}.json"


def list_runs() -> list[dict]:
    out = []
    for f in ROUNDS.glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        out.append({"id": r["id"], "title": r["title"], "model": r["model"], "updated": r.get("updated", 0),
                    "turns": sum(e["kind"] == "turn" for e in r["log"]), "finished": r.get("final") is not None,
                    "seats": [{"name": s["name"], "color": s["color"], "icon": s["icon"]} for s in r["seats"]]})
    return sorted(out, key=lambda r: r["updated"], reverse=True)


def get_run(rid: str) -> dict | None:
    try:
        return json.loads(_path(rid).read_text())
    except (FileNotFoundError, ValueError):
        return None


def delete_run(rid: str) -> bool:
    p = _path(rid)
    if p.exists():
        p.unlink()
        return True
    return False
