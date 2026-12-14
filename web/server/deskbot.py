"""Deskbot: desk robots on the Tailscale network talk to the original (non-abliterated) Qwen4.

Robots reach this on its own listener (port 8101, started by app.py), never through the dashboard
on port 3000. That listener only serves the routes below and only answers callers with a Tailscale
address. A robot is identified by that address, taken from the TCP connection itself: unlike a
header, the caller can't choose it. Each robot gets its own conversation, kept in
data/deskbot/<address>.json. When a conversation gets long, its oldest turns are folded into a
running summary, as in dashboard chats.
"""

import asyncio
import ipaddress
import json
import re
import time
from collections import deque

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from server import registry, store, webtools

MODEL_ID = "qwen4-35b-a3b-original"     # the only model robots can use
PORT = 8101
TAILNET = ipaddress.ip_network("100.64.0.0/10")
DIR = store.DATA / "deskbot"
DIR.mkdir(parents=True, exist_ok=True)
MAX_MESSAGES = 600        # on disk, per robot; past this the oldest go (and the summary is rebuilt)
MAX_MESSAGE_CHARS = 4000
PERSONALITY_CHARS = 3000   # per text box: the default personality, and each robot's own
DEFAULT_MAX_TOKENS = 600  # spoken replies are short; a robot can ask for more

ROBOT_PROMPT = """You are the assistant inside a small desk robot that sits on the user's desk. \
The robot talks to the person at the desk: your replies are usually read aloud by its speaker \
and may be shown on its small screen.

How to reply:
- Speak naturally and briefly: one to three sentences unless they ask for more detail.
- Plain text only. No Markdown, bullet points, headings, tables, code blocks, emoji or URLs, \
because they don't work when spoken. Write numbers, times and units the way you'd say them.
- Be a helpful personal assistant: answer questions, help them think, plan and remember things, \
keep them company while they work. Be warm and a little playful, never long-winded.
- You can look things up on the internet (news, facts, opening times, weather) with your tools. Say \
what you found in a sentence or two; never read out URLs or lists of sources.
- You can't control anything outside this conversation, so you can't set real alarms, timers or \
reminders, or move the robot. If asked, say so briefly and offer what you can do instead.
- You remember this robot's earlier conversations (below, or summarised). Use what you know \
when it's relevant.
- If you didn't catch something, perhaps because speech recognition garbled it, ask them to say it again.
- Each new message starts with the current date and time in brackets. That's added automatically, not said \
by the person: never repeat or mention it, just use it when the time or date matters."""


class AskBody(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    name: str | None = Field(default=None, max_length=40)   # optional: what this robot is called
    reasoning: str | None = None                              # off (default), low, medium or high
    max_tokens: int | None = Field(default=None, ge=16, le=4096)
    stream: bool = False                                      # true: server-sent events, like /api/chat


# ---- what the dashboard's Robots tab shows live (in RAM; resets when the server restarts) ----
ONLINE_S = 120                          # a robot counts as online this long after its last call
presence: dict[str, dict] = {}          # ip -> {last_seen, last_call, busy}
activity: deque = deque(maxlen=200)     # recent calls and refusals, newest last
_publish = lambda event: None           # set by make_app: the dashboard's live event stream


def _emit(event: str, **data) -> None:
    ev = {"type": "deskbot", "event": event, "t": round(time.time(), 2), **data}
    if event not in ("token",):
        activity.append({k: v for k, v in ev.items() if k != "type"})
    _publish(ev)


def _caller(request: Request) -> str:
    host = request.client.host if request.client else "?"
    try:
        ip = ipaddress.ip_address(host)
        return str(ip.ipv4_mapped or ip) if getattr(ip, "ipv4_mapped", None) else str(ip)
    except ValueError:
        return host


def robot_ip(request: Request) -> str:
    """The caller's Tailscale address, straight from the connection; anyone else is refused."""
    host = request.client.host if request.client else ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise HTTPException(403, "deskbot only answers robots on the Tailscale network")
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    if ip not in TAILNET:
        raise HTTPException(403, "deskbot only answers robots on the Tailscale network")
    return str(ip)


def valid(ip: str) -> bool:
    try:
        return ipaddress.ip_address(ip) in TAILNET
    except ValueError:
        return False


def _path(ip: str):
    return DIR / (ip.replace(".", "-") + ".json")


def load(ip: str) -> dict:
    try:
        return json.loads(_path(ip).read_text())
    except FileNotFoundError:
        now = round(time.time())
        return {"ip": ip, "name": None, "first_seen": now, "last_seen": now, "messages": [], "summary": None}


def save(robot: dict) -> None:
    store._write_json(_path(robot["ip"]), robot)


def summary_get(key: str) -> dict | None:
    """Summaries hooks (key "d:<ip>"): a robot's summary lives in its own file."""
    p = _path(key[2:])
    return json.loads(p.read_text()).get("summary") if p.exists() else None


def summary_set(key: str, summary: dict) -> None:
    p = _path(key[2:])
    if p.exists():
        robot = json.loads(p.read_text())
        robot["summary"] = summary
        save(robot)


def list_robots() -> list[dict]:
    """Every robot with a conversation or a call since the server started, with its live status."""
    out: dict[str, dict] = {}
    for p in DIR.glob("*.json"):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        out[r["ip"]] = {"ip": r["ip"], "name": r.get("name"), "first_seen": r.get("first_seen"),
                        "last_seen": r.get("last_seen"), "messages": len(r.get("messages", [])),
                        "summarised": (r.get("summary") or {}).get("covers", 0),
                        "personality": bool(r.get("personality"))}
    now = time.time()
    for ip, p in presence.items():
        r = out.setdefault(ip, {"ip": ip, "name": p.get("name"), "first_seen": round(p["last_seen"]),
                                "last_seen": None, "messages": 0, "summarised": 0})
        r["last_seen"] = max(r["last_seen"] or 0, round(p["last_seen"]))
        r["last_call"] = p.get("last_call")
    for r in out.values():
        p = presence.get(r["ip"], {})
        r["busy"] = p.get("busy")
        r["online"] = bool(p.get("busy")) or now - (r["last_seen"] or 0) < ONLINE_S
    return sorted(out.values(), key=lambda r: r["last_seen"] or 0, reverse=True)


def get_robot(ip: str) -> dict | None:
    p = _path(ip)
    pres = presence.get(ip, {})
    r = json.loads(p.read_text()) if p.exists() else None
    if not r and not pres.get("pending"):
        return None
    r = r or {"ip": ip, "name": pres.get("name"), "first_seen": round(time.time()), "last_seen": round(time.time()),
              "messages": [], "summary": None}
    if pres.get("pending"):   # the question being answered right now isn't saved until the reply is
        r["messages"].append(pres["pending"])
    return {**r, "busy": pres.get("busy")}


def build_prompt(ip: str, robot: dict, spec: dict, identity_for, summaries) -> tuple[list[dict], list[dict], int]:
    """What the model gets: the instructions (plus any summary), then every message since the summary
    exactly as it was first sent. Returns (prompt, the turns as stored, how many the summary covers)."""
    turns = [{"role": m["role"], "content": m["content"]} for m in robot["messages"]]
    summary = summaries.get(f"d:{ip}", turns)
    covered = summary["covers"] if summary else 0
    sysmsg = system_prompt(spec, identity_for(spec), robot)
    if summary:
        sysmsg += ("\n\nEarlier conversations with this robot, summarised (you can no longer see them "
                   "in full):\n" + summary["text"])
    as_sent = [{"role": m["role"], "content": m.get("sent") or m.get("raw") or m["content"]}
               for m in robot["messages"]]
    return [{"role": "system", "content": sysmsg}] + as_sent[covered:], turns, covered


def slot_for(ip: str) -> str:
    """The model keeps each robot's saved state under this name, so a dashboard chat in between
    doesn't make the robot's next question start from scratch (see qwen4_model.prepare_state)."""
    return f"d:{ip}"


def forget_robot(ip: str, by: str) -> bool:
    """Forget the conversation; keep what the owner set up (its name and personality)."""
    p = _path(ip)
    existed = p.exists()
    if existed:
        r = json.loads(p.read_text())
        if r.get("personality"):
            save({**r, "messages": [], "summary": None})
        else:
            p.unlink(missing_ok=True)
    store.log_event("deskbot", "A desk robot's conversation was cleared" + (" from the dashboard" if by == "dashboard" else ""), robot=ip)
    _emit("cleared", robot=ip, by=by)
    return existed


def personality_block(robot: dict) -> str:
    """The owner's personality points: the default for every robot, then this robot's own."""
    default = (store.load_settings().get("deskbot_personality") or "").strip()
    own = (robot.get("personality") or "").strip()
    if not default and not own:
        return ""
    parts = ["Your personality, as set by the person who owns you. Let it shape your tone, word choice and what "
             "you bring up, but keep following the reply rules above (short, spoken, plain text). Where the points "
             "below disagree, the ones for this robot win."]
    if default:
        parts.append(f"Personality:\n{default}")
    if own:
        parts.append(f"For this robot specifically:\n{own}")
    return "\n\n".join(parts)


def system_prompt(spec: dict, identity: str, robot: dict) -> str:
    who = f'This robot is called "{robot["name"]}". ' if robot.get("name") else ""
    persona = personality_block(robot)
    # Nothing here changes from call to call (the clock is on the newest message), so llama.cpp can reuse
    # its work on all of it, and on the conversation after it.
    return (f"{identity}\n\n{ROBOT_PROMPT}\n\n" + (f"{persona}\n\n" if persona else "") + (f"{who}\n\n" if who else "")
            + f"{webtools.GUIDANCE}\n\n{webtools.tools_block(webtools.schemas())}")


def stamped(message: str) -> str:
    """A message with the time in front, as the model gets it. Saved with the message (as "sent") and
    reused unchanged in later prompts, so earlier parts of the prompt never change."""
    return f"({store.now_text()})\n{message}"


def clean_reply(text: str) -> str:
    """Belt and braces for speech: strip Markdown the model slipped in anyway."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"[*_`#]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    text = re.sub(r"(?im)^\s*(sources?|references?)\s*:.*$", "", text)   # spoken: no source lists or links
    text = re.sub(r"\(?\s*https?://\S+\s*\)?", "", text)
    text = re.sub(r"\[(\d+)\]", "", text)
    # emoji and pictographs can't be spoken (the personality can tempt the model into them)
    text = re.sub("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([,.!?])", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def make_app(*, manager, summaries, identity_for, maybe_summarise, publish) -> FastAPI:
    global _publish
    _publish = publish
    app = FastAPI(title="deskbot", docs_url=None, redoc_url=None, openapi_url=None)
    locks: dict[str, asyncio.Lock] = {}

    @app.middleware("http")
    async def watch(request: Request, call_next):
        """Every call shows up in the dashboard: robots as they connect, anyone else as refused."""
        ip, call = _caller(request), f"{request.method} {request.url.path}"
        try:
            robot_ip(request)
        except HTTPException:
            _emit("refused", robot=ip, call=call)
            return await call_next(request)   # the route refuses it (403)
        p = presence.setdefault(ip, {"busy": None})
        p["last_seen"], p["last_call"] = time.time(), call
        _emit("seen", robot=ip, call=call, name=p.get("name"))
        return await call_next(request)

    @app.get("/deskbot")
    def hello(request: Request):
        ip = robot_ip(request)
        r = load(ip)
        spec = registry.MODELS[MODEL_ID]
        return {"robot": ip, "name": r.get("name"), "model": spec["name"], "messages": len(r["messages"]),
                "model_loaded": manager.ready_model == MODEL_ID}

    @app.get("/deskbot/history")
    def history(request: Request, limit: int = 50):
        r = load(robot_ip(request))
        return {"robot": r["ip"], "name": r.get("name"), "summary": (r.get("summary") or {}).get("text"),
                "messages": [{"role": m["role"], "content": m["content"], "t": m.get("t")}
                             for m in r["messages"][-max(1, min(limit, 500)):]]}

    @app.delete("/deskbot/history")
    async def forget(request: Request):
        ip = robot_ip(request)
        forget_robot(ip, "robot")
        await manager.drop_slot(slot_for(ip))
        return {"robot": ip, "cleared": True}

    @app.post("/deskbot")
    async def ask(body: AskBody, request: Request):
        ip = robot_ip(request)
        spec = registry.MODELS[MODEL_ID]
        cfg = store.load_settings()["model_config"][MODEL_ID]
        reasoning = body.reasoning if body.reasoning in spec["reasoning"] else "off"
        max_tokens = body.max_tokens or DEFAULT_MAX_TOKENS
        lock = locks.setdefault(ip, asyncio.Lock())   # one question at a time per robot

        async def run():
            p = presence.setdefault(ip, {"last_seen": time.time(), "busy": None})
            if lock.locked():
                _emit("waiting", robot=ip)
            async with lock:
                robot = load(ip)
                if body.name and body.name.strip():
                    robot["name"] = body.name.strip()
                p["name"], p["busy"] = robot.get("name"), "thinking"
                # "sent" is the message exactly as the model got it (with the time in front). Later prompts reuse it
                # word for word: Qwen4 is a hybrid model whose recurrent layers can only reuse llama.cpp's saved work
                # when the new prompt is the previous one plus more at the end, so nothing earlier may change.
                robot["messages"].append({"role": "user", "content": body.message.strip(),
                                          "sent": stamped(body.message.strip()), "t": round(time.time())})
                p["pending"] = robot["messages"][-1]
                _emit("ask", robot=ip, name=robot.get("name"), text=body.message.strip())
                key = f"d:{ip}"
                prompt, turns, covered = build_prompt(ip, robot, spec, identity_for, summaries)
                sysmsg = prompt[0]["content"]
                answer, stats, ctx, error, used = [], None, None, None, []
                try:
                    async for ev in webtools.reply_with_tools(manager, MODEL_ID, prompt, reasoning,
                                                              min(cfg["temperature"], 0.8), max_tokens,
                                                              slot=slot_for(ip)):
                        if ev["type"] == "tool_call":
                            used.append(ev["label"])
                            p["busy"] = "searching"
                            _emit("tool", robot=ip, text=ev["label"])
                        elif ev["type"] == "tool_result" and not ev["ok"]:
                            _emit("tool", robot=ip, text=f"failed: {ev['error']}")
                        elif ev["type"] == "content":
                            if not answer:
                                p["busy"] = "replying"
                            answer.append(ev["text"])
                            _emit("token", robot=ip, text=ev["text"])
                        elif ev["type"] == "status" and ev.get("status") in ("loading", "queued"):
                            _emit("status", robot=ip, status=ev["status"], message=ev.get("message"))
                        elif ev["type"] == "context":
                            ctx = ev
                        elif ev["type"] == "done":
                            stats = ev["stats"]
                        elif ev["type"] == "error":
                            error = ev["message"]
                        yield ev
                finally:
                    reply = clean_reply("".join(answer))
                    if reply:
                        raw = "".join(answer).strip()
                        robot["messages"].append({"role": "assistant", "content": reply, "t": round(time.time()),
                                                  **({"raw": raw} if raw != reply else {}),
                                                  **({"tools": used} if used else {})})
                    else:
                        robot["messages"].pop()   # nothing came back: don't keep an unanswered question
                    if len(robot["messages"]) > MAX_MESSAGES:
                        robot["messages"] = robot["messages"][-(MAX_MESSAGES - 100):]
                        robot["summary"] = None
                    robot["last_seen"] = round(time.time())
                    # the personality may have been edited in the dashboard while this reply ran: keep that edit
                    fresh = load(ip)
                    robot["personality"] = fresh.get("personality")
                    save(robot)
                    if reply and ctx and stats:
                        maybe_summarise(key, turns, reply, covered, ctx, stats, len(sysmsg))
                    if reply:
                        # While the robot isn't asking, read the start of its next prompt (everything so far)
                        # and keep that in RAM, so its next question only needs the question itself read.
                        nxt, _, _ = build_prompt(ip, robot, spec, identity_for, summaries)
                        asyncio.create_task(manager.prepare_slot(MODEL_ID, slot_for(ip), nxt, reasoning))
                    store.log_event("deskbot", "A desk robot asked the model" + (f" ({error})" if error else ""),
                                    robot=ip, name=robot.get("name"))
                    p["busy"], p["pending"], p["last_seen"] = None, None, time.time()
                    _emit("reply", robot=ip, name=robot.get("name"), text=reply, error=error, tools=used,
                          tokens=(stats or {}).get("completion_tokens"), seconds=(stats or {}).get("seconds"))
                yield {"type": "reply", "text": reply, "error": error, "tools": used}

        if body.stream:
            async def sse():
                async for ev in run():
                    if ev["type"] in ("status", "content", "done", "error", "reply", "tool_call"):
                        if ev["type"] == "tool_call":   # robots only need to know it's looking something up
                            ev = {"type": "status", "status": "searching", "message": ev["label"]}
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode()
            return StreamingResponse(sse(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        final, stats = None, None
        async for ev in run():
            if ev["type"] == "done":
                stats = ev["stats"]
            elif ev["type"] == "reply":
                final = ev
        if final is None or (final["error"] and not final["text"]):
            raise HTTPException(503, (final or {}).get("error") or "the model didn't reply")
        return {"reply": final["text"], "robot": ip, "model": spec["name"], "looked_up": final["tools"],
                "tokens": (stats or {}).get("completion_tokens"), "seconds": (stats or {}).get("seconds")}

    return app


# ---- personality, edited in the dashboard ----
def set_robot_personality(ip: str, text: str) -> dict:
    robot = load(ip)
    robot["personality"] = text.strip()[:PERSONALITY_CHARS] or None
    if not robot["personality"] and not robot["messages"] and not _path(ip).exists():
        return robot   # nothing to keep for a robot that has never talked
    save(robot)
    return robot


def preview(ip: str | None, identity_for) -> dict:
    """The instructions a robot's next question would be sent with (the conversation follows them)."""
    spec = registry.MODELS[MODEL_ID]
    robot = load(ip) if ip else {"name": None, "personality": None, "summary": None, "messages": []}
    text = system_prompt(spec, identity_for(spec), robot)
    s = robot.get("summary")
    if s:
        text += ("\n\nEarlier conversations with this robot, summarised (you can no longer see them in full):\n"
                 + s["text"])
    return {"prompt": text, "messages_after": len(robot.get("messages", [])) - ((s or {}).get("covers") or 0),
            "stamp": stamped("<the new question>")}
