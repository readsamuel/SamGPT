"""The dashboard's API. Run with:  uvicorn server.app:app --host 127.0.0.1 --port 8100  (from web/)

The Next.js UI proxies /api/* here, so this only needs to listen on localhost.
"""

import asyncio
import contextlib
import json
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import uvicorn

from server import agent, deskbot, registry, roundtable, sandbox, store, system, webtools
from server.power import Power, PowerError
from server.helpers import Helpers
from server.knowledge import TITLE_PROMPT, ChatIndex, Memory, Summaries, chat_turns, clean_title, fold_point
from server.manager import LoadError, Manager

manager = Manager()
# the CPU helpers' background jobs wait while the main model is replying or has requests waiting
helpers = Helpers(is_busy=lambda: manager.state["active"] is not None or manager.waiting > 0)
memory = Memory(helpers)
index = ChatIndex(helpers)
summaries = Summaries(helpers)
summaries.external["d:"] = (deskbot.summary_get, deskbot.summary_set)
SUMMARISE_AT = 0.70      # summarise once the next prompt would use this much of the budget...
SUMMARISE_TO = 0.45      # ...folding the oldest messages in until the rest use about this much
history: deque = deque(maxlen=300)           # 10 minutes of 2-second system samples
# incognito chats: each user message as the model got it (see "sent" in chat()), in RAM only, by session
incognito_sent: dict[str, list[tuple[str, str]]] = {}
subscribers: set[asyncio.Queue] = set()

BASE_PROMPT = ("You are a helpful assistant. "
               "Be clear and concise, use Markdown when it helps, and say so when you don't know something.")


def publish(event: dict) -> None:
    for q in list(subscribers):
        if q.qsize() < 100:  # a stalled browser tab shouldn't grow without limit
            q.put_nowait(event)


power = Power(manager=manager, helpers=helpers, publish=publish,
              log=lambda kind, message: store.log_event(kind, message))
manager.listeners.append(lambda state: publish({"type": "state", "state": state}))
helpers.listeners.append(lambda state: publish({"type": "helpers", "helpers": state}))


async def sampler() -> None:
    n = 0
    while True:
        s = await asyncio.to_thread(system.sample, manager.state["pid"])
        history.append(s)
        publish({"type": "system", "system": s})
        n += 1
        if n % 5 == 0 and helpers.state["pid"]:  # the helpers' memory use, every 10 s
            publish({"type": "helpers", "helpers": helpers.snapshot()})
        await asyncio.sleep(2)


async def start_helpers() -> None:
    await helpers.start(store.load_settings()["helper_threads"])
    # index any saved chats that aren't searchable yet, one background job per chat
    for c in store.list_conversations():
        convo = store.get_conversation(c["id"])
        if convo and index.stale(convo):
            helpers.background("index", lambda cid=c["id"]: index.update(cid))


async def name_chat(cid: str) -> None:
    c = store.get_conversation(cid)
    if not c or c.get("title_source") != "message":
        return
    first = next((m["content"] for m in c["messages"] if m["role"] == "user"), "")
    title = clean_title(await helpers.complete(TITLE_PROMPT.format(text=first[:2000]), max_tokens=24))
    c = store.get_conversation(cid)  # read it again: it may have changed meanwhile
    if title and c and c.get("title_source") == "message":
        c["title"], c["title_source"] = title, "helper"
        store.save_conversation(c)
        publish({"type": "conversations"})


@asynccontextmanager
async def lifespan(_app):
    tasks = [asyncio.create_task(sampler()), asyncio.create_task(manager.idle_watch())]
    store.log_event("server", "Dashboard server started")
    sandbox.clean_stale()
    if store.load_settings()["helpers_enabled"]:
        tasks.append(asyncio.create_task(start_helpers()))
    robots = asyncio.create_task(serve_deskbot())
    startup = store.load_settings()["startup_model"]
    if startup:
        try:
            manager.start_load(startup)
        except LoadError as e:
            store.log_event("error", f"Couldn't load the startup model: {e}", model=startup)
    yield
    store.log_event("server", "Dashboard server stopping")
    if deskbot_server:
        deskbot_server.should_exit = True
    with contextlib.suppress(Exception):
        await asyncio.wait_for(robots, 5)
    await helpers.stop("server stopping")
    await manager.shutdown()
    for t in tasks:
        t.cancel()


app = FastAPI(title="SamGPT dashboard", lifespan=lifespan)


# ---- desk robots: their own listener on port 8101 (Tailscale callers only; see deskbot.py) ----
class _QuietServer(uvicorn.Server):
    """A second server in this process: leave signal handling to the main one."""
    @contextlib.contextmanager
    def capture_signals(self):
        yield


deskbot_server: _QuietServer | None = None


async def serve_deskbot() -> None:
    global deskbot_server
    robot_app = deskbot.make_app(manager=manager, summaries=summaries, identity_for=lambda s: identity_for(s),
                                 maybe_summarise=lambda *a: maybe_summarise(*a), publish=publish)
    deskbot_server = _QuietServer(uvicorn.Config(robot_app, host="0.0.0.0", port=deskbot.PORT, log_level="warning",
                                                 timeout_graceful_shutdown=3))
    try:
        await deskbot_server.serve()
    except (Exception, SystemExit) as e:   # uvicorn exits if the port is taken: the dashboard carries on
        store.log_event("error", f"The desk robot listener couldn't start on port {deskbot.PORT}: {e}")


def sse(obj) -> bytes:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode()


SSE_HEADERS = {"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"}


# ---- status ----
@app.get("/api/health")
def health():
    return {"ok": True, "state": manager.state["status"]}


@app.get("/api/state")
def state():
    return manager.snapshot()


@app.get("/api/events")
async def events(request: Request):
    """Server-sent events: the model state whenever it changes, and system readings every 2 s."""
    q: asyncio.Queue = asyncio.Queue()
    subscribers.add(q)

    async def stream():
        try:
            yield sse({"type": "state", "state": manager.snapshot()})
            if power.at is not None:
                yield sse({"type": "power", "power": power.snapshot()})
            if history:
                yield sse({"type": "system", "system": history[-1]})
            while not await request.is_disconnected():
                try:
                    yield sse(await asyncio.wait_for(q.get(), 15))
                except asyncio.TimeoutError:
                    yield b": keepalive\n\n"
        finally:
            subscribers.discard(q)

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


# ---- the PC's power ----
@app.get("/api/power")
def power_state():
    return power.snapshot()


@app.post("/api/power/shutdown")
async def power_shutdown():
    try:
        return await power.shutdown()
    except PowerError as e:
        raise HTTPException(500, str(e))


@app.post("/api/power/cancel")
async def power_cancel():
    try:
        result = await power.cancel()
    except PowerError as e:
        raise HTTPException(500, str(e))
    was = result.pop("unloaded")
    if was:   # cancelled after the model was unloaded: put things back as they were
        if was["helpers"]:
            asyncio.create_task(start_helpers())
        if was["model"]:
            with contextlib.suppress(LoadError):
                manager.start_load(was["model"])
    return result


@app.get("/api/system")
def system_info():
    return {"current": history[-1] if history else system.sample(manager.state["pid"]), "history": list(history)}


# ---- models ----
@app.get("/api/models")
def models():
    settings = store.load_settings()
    return [{"id": mid, **spec, "web": webtools.allowed(spec), "values": settings["model_config"][mid],
             "loaded": manager.state["model"] == mid and manager.state["status"] in ("ready", "loading"),
             "last_load_s": manager.load_seconds.get(mid)} for mid, spec in registry.MODELS.items()]


class LoadBody(BaseModel):
    config: dict | None = None
    force: bool = False


@app.post("/api/models/{model_id}/load", status_code=202)
async def load(model_id: str, body: LoadBody | None = None):
    body = body or LoadBody()
    if body.config is not None:  # loading with new settings also saves them
        s = store.load_settings()
        s["model_config"][model_id] = registry.clean_config(model_id, body.config)
        store.save_settings(s)
    try:
        manager.start_load(model_id, body.config, force=body.force)
    except LoadError as e:
        raise HTTPException(409, str(e))
    return manager.snapshot()


@app.post("/api/models/unload")
async def unload():
    if manager.load_task and not manager.load_task.done():
        manager.load_task.cancel()
        await asyncio.gather(manager.load_task, return_exceptions=True)
    result = await manager.unload("unloaded from the dashboard")
    return {"state": manager.snapshot(), "result": result}


# ---- settings, performance, activity ----
@app.get("/api/settings")
def get_settings():
    return store.load_settings()


@app.put("/api/settings")
async def put_settings(body: dict):
    s = store.load_settings()
    before = (s["helpers_enabled"], s["helper_threads"])
    for key in ("startup_model", "default_model", "idle_unload_minutes", "save_conversations", "system_prompt",
                "helpers_enabled", "helper_threads", "memory_enabled", "smart_titles"):
        if key in body:
            s[key] = body[key]
    for mid, values in (body.get("model_config") or {}).items():
        if mid in registry.MODELS:
            s["model_config"][mid] = registry.clean_config(mid, {**s["model_config"][mid], **values})
    s["idle_unload_minutes"] = max(0, int(s["idle_unload_minutes"] or 0))
    s["helper_threads"] = max(1, min(16, int(s["helper_threads"] or 6)))
    saved = store.save_settings(s)
    if (s["helpers_enabled"], s["helper_threads"]) != before:
        await helpers.stop("settings changed")
        if s["helpers_enabled"]:
            asyncio.create_task(start_helpers())
    return saved


# ---- CPU helpers, memory and search ----
@app.get("/api/helpers")
def helpers_state():
    return helpers.snapshot()


@app.post("/api/helpers/restart")
async def helpers_restart():
    await helpers.stop("restarted from the dashboard")
    asyncio.create_task(start_helpers())
    return {"ok": True}


@app.get("/api/search")
async def search(q: str = ""):
    try:
        return await index.search(q[:500])
    except Exception:  # helpers down or busy: search just falls back to titles in the UI
        return []


@app.get("/api/memory")
def memory_list():
    titles = {c["id"]: c["title"] for c in store.list_conversations()}
    return [{**f, "source_title": titles.get(f.get("source"))} for f in reversed(memory.facts())]


@app.post("/api/memory")
async def memory_add(body: dict):
    text = (body.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "empty fact")
    if not helpers.ready:
        raise HTTPException(503, "the CPU helpers aren't running")
    fact = await memory.add(text, how="added")
    if not fact:
        raise HTTPException(409, "That's already remembered.")
    store.log_event("memory", f"Added by you: {text}")
    return fact


@app.delete("/api/memory/{fact_id}")
def memory_remove(fact_id: str):
    return {"deleted": memory.remove(fact_id)}


@app.delete("/api/memory")
def memory_clear():
    n = memory.clear()
    store.log_event("memory", f"Memory cleared ({n} facts)")
    return {"deleted": n}


@app.get("/api/perf")
def perf():
    entries = store.perf()
    summary = {}
    for mid in registry.MODELS:
        rows = [e for e in entries if e["model"] == mid and not e.get("cancelled") and e.get("tokens_per_second")]
        if rows:
            tps = sorted(e["tokens_per_second"] for e in rows)
            summary[mid] = {"requests": len(rows),
                            "avg_tps": round(sum(tps) / len(tps), 1),
                            "median_tps": tps[len(tps) // 2],
                            "best_tps": tps[-1],
                            "avg_ttft": round(sum(e["ttft"] for e in rows) / len(rows), 2),
                            "tokens": sum(e["completion_tokens"] or 0 for e in rows)}
    return {"entries": entries[-200:], "summary": summary}


@app.get("/api/activity")
def activity():
    return list(reversed(store.events()))


# ---- conversations ----
@app.get("/api/conversations")
def conversations():
    return store.list_conversations()


@app.get("/api/conversations/{cid}")
def conversation(cid: str):
    c = store.get_conversation(cid)
    if not c:
        raise HTTPException(404, "no such conversation")
    return c


@app.patch("/api/conversations/{cid}")
def rename(cid: str, body: dict):
    if not store.rename_conversation(cid, body.get("title", "")):
        raise HTTPException(404, "no such conversation")
    return {"ok": True}


@app.delete("/api/conversations/{cid}")
async def delete(cid: str):
    deleted = store.delete_conversation(cid)
    await manager.drop_slot(chat_slot(cid))
    index.remove(cid)
    forgot = memory.remove_source(cid)   # what was learned from a chat goes with it
    return {"deleted": deleted, "forgot": forgot}


# ---- chat ----
def chat_slot(key: str) -> str:
    """The model keeps each chat's saved state under this name, so switching between chats (or a robot
    asking something in between) doesn't make the chat's next message start from scratch."""
    return f"c:{key}"


class ChatBody(BaseModel):
    messages: list[dict]                 # the whole conversation so far, ending with the new user message
    model: str | None = None
    conversation_id: str | None = None
    reasoning: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    incognito: bool = False
    session_id: str | None = None        # incognito chats: identifies the chat for its RAM-only summary
    web: bool = False                    # let the model search the web (only models allowed the web)


def identity_for(spec: dict) -> str:
    """Always say which model this is: without it, Qwen models often claim to be another vendor's assistant."""
    return (spec.get("identity") or f"You are {spec['name']}.") + (
        " You are running locally on the user's own computer through their private dashboard. "
        "You are not Claude, ChatGPT, Gemini or any other company's assistant; if asked what you are, "
        "say you are this model.")


@app.post("/api/chat")
async def chat(body: ChatBody, request: Request):
    settings = store.load_settings()
    model_id = body.model or manager.ready_model or settings["default_model"]
    if model_id not in registry.MODELS:
        raise HTTPException(400, f"unknown model {model_id!r}")
    spec, cfg = registry.MODELS[model_id], settings["model_config"][model_id]
    reasoning = body.reasoning if body.reasoning in spec["reasoning"] else spec["default_reasoning"]
    history_msgs = chat_turns(body.messages)
    if not history_msgs or history_msgs[-1]["role"] != "user":
        raise HTTPException(400, "the last message must be from the user")
    # llama.cpp reuses its work on the previous prompt, and with Qwen4's hybrid (partly recurrent) layers only
    # when the new prompt is the old one plus more at the end. So nothing earlier may change between messages:
    # the system prompt stays fixed, and what changes every time (the clock, the memories picked for this
    # message) goes in front of the newest message. That text is kept as the message's "sent" version and
    # reused word for word in later prompts.
    system_prompt = identity_for(spec) + "\n\n" + (settings["system_prompt"] or BASE_PROMPT) + \
        "\n\nThe user's newest message starts with a <context> block that the dashboard adds automatically: the " \
        "current date and time, and sometimes things you remember about the user from earlier chats. The user " \
        "didn't write it and can't see it, so don't mention it; use what's relevant."
    # memory: never in incognito chats
    use_memory = settings["memory_enabled"] and not body.incognito
    memories = []
    if use_memory:
        try:
            memories = await memory.relevant(history_msgs[-1]["content"])
        except Exception as e:  # memory is a bonus: never fail the reply over it
            store.log_event("warning", f"Couldn't look up memories: {e}")
    save = settings["save_conversations"] and not body.incognito
    old = store.get_conversation(body.conversation_id) if save and body.conversation_id else None
    skey = f"s:{body.session_id[:40]}" if body.incognito and body.session_id else None
    # each earlier user message as the model got it, matched in order and only while the text is unchanged
    before = ([((m.get("content") or "").strip(), m.get("sent")) for m in old["messages"] if m.get("role") == "user"] if old
              else incognito_sent.get(skey, []) if skey else [])
    users = [i for i, m in enumerate(history_msgs) if m["role"] == "user"]
    sent_list: list[tuple[str, str]] = []
    for k, i in enumerate(users[:-1]):
        text = history_msgs[i]["content"]
        sent = before[k][1] if k < len(before) and before[k][0] == text and before[k][1] else None
        sent_list.append((text, sent or text))
    earlier = "\n".join(s for _, s in sent_list)
    memories = [m for m in memories if m["text"] not in earlier]   # already told in this chat: don't repeat
    context = f"Current date and time: {store.now_text()}."
    if memories:
        context += ("\nThings you know about the user from earlier chats. Use them only when they're relevant, and "
                    "don't mention them otherwise:\n" + "\n".join(f"- {m['text']}" for m in memories))
    newest_sent = f"<context>\n{context}\n</context>\n\n{history_msgs[-1]['content']}"
    sent_list.append((history_msgs[-1]["content"], newest_sent))
    as_sent = list(history_msgs)
    for (_, sent), i in zip(sent_list, users):
        as_sent[i] = {**history_msgs[i], "content": sent}

    convo = None
    if save:
        convo = old or store.new_conversation(model_id)
        convo["messages"] = [m for m in body.messages if m.get("role") in ("user", "assistant")]
        k = 0
        for m in convo["messages"]:
            if m["role"] == "user" and k < len(sent_list):
                if sent_list[k][1] != m["content"]:
                    m["sent"] = sent_list[k][1]
                k += 1
        convo["model"] = model_id
        store.save_conversation(convo)
    elif skey:
        if len(incognito_sent) > 50 and skey not in incognito_sent:
            incognito_sent.pop(next(iter(incognito_sent)))
        incognito_sent[skey] = sent_list
    key = convo["id"] if convo else skey

    # long chats: the oldest messages may already be folded into a running summary
    summary = summaries.get(key, history_msgs)
    covered = summary["covers"] if summary else 0
    if summary:
        system_prompt += ("\n\nThis conversation started before the messages below. Summary of the earlier part, "
                          "which you can no longer see in full:\n" + summary["text"])
    web = body.web and webtools.allowed(spec)
    if web:
        system_prompt += "\n\n" + webtools.GUIDANCE + " When you used web pages, list them as sources (URLs) at the end." \
            "\n\n" + webtools.tools_block(webtools.schemas())
    prompt = [{"role": "system", "content": system_prompt}] + as_sent[covered:]

    async def stream():
        yield sse({"type": "start", "conversation_id": convo["id"] if convo else None, "model": model_id,
                   "reasoning": reasoning, "saved": save, "web": web,
                   "memories": [{"id": m["id"], "text": m["text"]} for m in memories]})
        answer, thinking, stats, stopped, started, ctx, used = [], [], None, True, time.time(), None, []
        temperature, max_tokens = body.temperature or cfg["temperature"], body.max_tokens or cfg["max_tokens"]
        slot = chat_slot(key) if key else None
        events = (webtools.reply_with_tools(manager, model_id, prompt, reasoning, temperature, max_tokens, slot=slot)
                  if web else manager.generate(model_id, prompt, reasoning, temperature, max_tokens, slot=slot))
        try:
            async for ev in events:
                if ev["type"] == "tool_call":
                    used.append({"name": ev["name"], "label": ev["label"], "arguments": ev["arguments"]})
                elif ev["type"] == "tool_result" and used:
                    used[-1].update(ok=ev["ok"], summary=ev["summary"], sources=ev["sources"], error=ev["error"])
                elif ev["type"] == "content":
                    answer.append(ev["text"])
                elif ev["type"] == "reasoning":
                    thinking.append(ev["text"])
                elif ev["type"] == "context":
                    ev = ctx = {**ev, "summarized": covered, "summarizing": key in summaries.running}
                elif ev["type"] == "done":
                    stats, stopped = ev["stats"], ev["cancelled"]
                elif ev["type"] == "error":
                    stopped = False
                yield sse(ev)
        finally:  # also runs when the browser disconnects: keep what was written so far
            reply = "".join(answer).strip()
            if ctx and stats and reply and key:
                maybe_summarise(key, history_msgs, reply, covered, ctx, stats, len(system_prompt))
            if reply and slot:
                # While the user reads and types, read this chat as its next prompt will start (this prompt plus
                # the reply as the browser will send it back) and keep that in RAM for the next message.
                asyncio.create_task(manager.prepare_slot(model_id, slot, prompt + [{"role": "assistant", "content": reply}],
                                                         reasoning))
            if convo is not None and (answer or thinking):
                convo["messages"].append({
                    "role": "assistant", "content": reply, "reasoning": "".join(thinking).strip(),
                    "model": model_id, "stats": stats, "stopped": stopped,
                    "memories": [m["text"] for m in memories], "t": started,
                    **({"tools": used} if used else {})})
                if ctx:
                    convo["context"] = {**ctx, "completion_tokens": (stats or {}).get("completion_tokens")}
                # a helper job may have changed the chat while this reply ran: keep its work
                fresh = store.get_conversation(convo["id"]) or {}
                for field in ("summary", "title", "title_source"):
                    if field in fresh and (field != "title" or fresh.get("title_source") != "message"):
                        convo[field] = fresh[field]
                store.save_conversation(convo)
                cid, user_text = convo["id"], history_msgs[-1]["content"]
                if settings["smart_titles"] and convo.get("title_source") == "message":
                    helpers.background("title", lambda: name_chat(cid))
                if use_memory:
                    helpers.background("memory", lambda: memory.learn(cid, user_text))
                helpers.background("index", lambda: index.update(cid))

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


def maybe_summarise(key: str, turns: list[dict], reply: str, covered: int, ctx: dict, stats: dict,
                    system_chars: int) -> None:
    """If the chat is getting close to the model's limit, have the helper fold its oldest messages
    into the summary in the background, so the next prompt fits without dropping anything."""
    budget = ctx["budget"]
    if ctx["prompt_tokens"] + (stats.get("completion_tokens") or 0) < SUMMARISE_AT * budget or key in summaries.running:
        return
    turns = [*turns, {"role": "assistant", "content": reply}]
    # this reply's real token count calibrates the chars -> tokens estimate for this model and chat
    sent_chars = system_chars + sum(len(t["content"]) for t in turns[covered:-1])
    ratio = ctx["prompt_tokens"] / max(1, sent_chars)
    upto = fold_point(turns, covered, ratio, int(SUMMARISE_TO * budget))
    if upto > covered:
        # roughly what the next prompt will use: system prompt, ~500-token summary, the messages kept
        estimate = int((system_chars + sum(len(t["content"]) + 30 for t in turns[upto:])) * ratio) + 500
        helpers.background("summary", lambda: summaries.update(key, turns, upto, publish, estimate))


@app.get("/api/deskbot/robots")
def deskbot_robots():
    spec = registry.MODELS[deskbot.MODEL_ID]
    return {"port": deskbot.PORT, "model": deskbot.MODEL_ID, "model_name": spec["name"], "online_s": deskbot.ONLINE_S,
            "robots": deskbot.list_robots(), "activity": list(deskbot.activity)[-60:]}


class PersonalityBody(BaseModel):
    text: str = ""


@app.get("/api/deskbot/personality")
def deskbot_personality():
    return {"default": store.load_settings()["deskbot_personality"], "rules": deskbot.ROBOT_PROMPT,
            "max_chars": deskbot.PERSONALITY_CHARS}


@app.put("/api/deskbot/personality")
def deskbot_set_personality(body: PersonalityBody):
    s = store.load_settings()
    s["deskbot_personality"] = body.text.strip()[:deskbot.PERSONALITY_CHARS]
    store.save_settings(s)
    store.log_event("deskbot", "The desk robots' personality was changed")
    return {"default": s["deskbot_personality"]}


@app.put("/api/deskbot/robots/{ip}/personality")
def deskbot_set_robot_personality(ip: str, body: PersonalityBody):
    if not deskbot.valid(ip):
        raise HTTPException(400, "not a Tailscale address")
    r = deskbot.set_robot_personality(ip, body.text)
    store.log_event("deskbot", "A desk robot's personality was changed", robot=ip)
    return {"ip": ip, "personality": r.get("personality")}


@app.get("/api/deskbot/prompt")
def deskbot_prompt(ip: str | None = None):
    if ip and not deskbot.valid(ip):
        raise HTTPException(400, "not a Tailscale address")
    return deskbot.preview(ip, identity_for)


@app.get("/api/deskbot/robots/{ip}")
def deskbot_robot(ip: str):
    r = deskbot.get_robot(ip) if deskbot.valid(ip) else None
    if not r:
        raise HTTPException(404, "no conversation with that robot")
    return r


@app.delete("/api/deskbot/robots/{ip}")
async def deskbot_forget(ip: str):
    if not deskbot.valid(ip):
        raise HTTPException(400, "not a Tailscale address")
    cleared = deskbot.forget_robot(ip, "dashboard")
    await manager.drop_slot(deskbot.slot_for(ip))
    return {"cleared": cleared}


@app.post("/api/chat/stop")
async def stop():
    return {"stopped": await manager.stop_generation()}


# ---- roundtable: several personas, played by the loaded model in turn ----
class PersonaBody(BaseModel):
    id: str | None = None
    name: str
    role: str = ""
    icon: str = "UserRound"
    color: str = "#3291ff"
    prompt: str = ""


class RoundtableBody(BaseModel):
    task: str
    seats: list[PersonaBody]
    model: str | None = None
    max_turns: int = 8
    reasoning: str | None = None


class SayBody(BaseModel):
    text: str


@app.get("/api/personas")
def personas():
    return roundtable.all_personas()


@app.post("/api/personas")
def save_persona(body: PersonaBody):
    return roundtable.save_persona(body.model_dump())


@app.delete("/api/personas/{pid}")
def delete_persona(pid: str):
    if not roundtable.delete_persona(pid):
        raise HTTPException(404, "no such persona of yours")
    return {"deleted": pid}


@app.post("/api/roundtable")
async def roundtable_run(body: RoundtableBody):
    settings = store.load_settings()
    model_id = body.model or manager.ready_model or settings["default_model"]
    if model_id not in registry.MODELS:
        raise HTTPException(400, f"unknown model {model_id!r}")
    task = body.task.strip()
    if not task:
        raise HTTPException(400, "give the table a task")
    seats, seen = [], set()
    for p in body.seats[:roundtable.MAX_SEATS]:
        p = roundtable.clean_persona(p.model_dump())
        if p["id"] not in seen:
            seen.add(p["id"])
            seats.append(p)
    if len(seats) < 2:
        raise HTTPException(400, "seat at least two personas")
    spec, cfg = registry.MODELS[model_id], settings["model_config"][model_id]
    reasoning = body.reasoning if body.reasoning in spec["reasoning"] else spec["default_reasoning"]
    rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]

    async def stream():
        async for ev in roundtable.run(manager, rid=rid, model_id=model_id, identity=identity_for(spec), seats=seats,
                                       task=task[:6000], max_turns=max(2, min(30, body.max_turns)),
                                       reasoning=reasoning, temperature=cfg["temperature"],
                                       save=settings["save_conversations"]):
            yield sse(ev)

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/roundtable/{rid}/say")
def roundtable_say(rid: str, body: SayBody):
    text = body.text.strip()[:4000]
    if not roundtable.runs.live(rid):
        raise HTTPException(404, "that roundtable isn't running")
    if text:
        roundtable.runs.inbox[rid].append(text)
    return {"queued": bool(text)}


@app.post("/api/roundtable/{rid}/stop")
async def roundtable_stop(rid: str):
    if not roundtable.runs.live(rid):
        return {"stopped": False}
    roundtable.runs.stopping.add(rid)
    if rid in roundtable.runs.generating:
        await manager.stop_generation()
    return {"stopped": True}


@app.get("/api/roundtables")
def roundtables():
    return roundtable.list_runs()


@app.get("/api/roundtables/{rid}")
def get_roundtable(rid: str):
    r = roundtable.get_run(rid)
    if r is None:
        raise HTTPException(404, "no such roundtable")
    return r


@app.delete("/api/roundtables/{rid}")
def delete_roundtable(rid: str):
    if not roundtable.delete_run(rid):
        raise HTTPException(404, "no such roundtable")
    return {"deleted": rid}


# ---- agent: the model calls tools that run in the sandbox ----
class AgentBody(BaseModel):
    task: str
    model: str | None = None
    max_steps: int = 10
    reasoning: str | None = None
    auto_approve: bool = False


class ApproveBody(BaseModel):
    call_id: str
    allow: bool


class AutoBody(BaseModel):
    auto_approve: bool


def agent_info(model_id: str) -> dict:
    spec = registry.MODELS[model_id]
    mode = agent.sandbox_mode(spec)
    return {"model": model_id, "mode": mode, "abliterated": bool(spec.get("uncensored", True)),
            "tools": [{"name": t["name"], "needs_approval": t["needs_approval"]} for t in agent.tools_for(mode)],
            "limits": {"timeout_s": sandbox.TIMEOUT_S, "memory_gb": sandbox.MEMORY_BYTES // 1024 ** 3,
                       "file_mb": sandbox.FILE_BYTES // 1024 ** 2, "scratch_mb": sandbox.SCRATCH_LIMIT // 1024 ** 2}}


@app.get("/api/agent/info")
def agent_info_route(model: str):
    if model not in registry.MODELS:
        raise HTTPException(404, "unknown model")
    return agent_info(model)


@app.post("/api/agent")
async def agent_run(body: AgentBody):
    settings = store.load_settings()
    model_id = body.model or manager.ready_model or settings["default_model"]
    if model_id not in registry.MODELS:
        raise HTTPException(400, f"unknown model {model_id!r}")
    task = body.task.strip()
    if not task:
        raise HTTPException(400, "give the agent a task")
    spec, cfg = registry.MODELS[model_id], settings["model_config"][model_id]
    reasoning = body.reasoning if body.reasoning in spec["reasoning"] else spec["default_reasoning"]
    rid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]

    async def stream():
        async for ev in agent.run(manager, rid=rid, model_id=model_id, spec=spec, identity=identity_for(spec),
                                  task=task[:8000], max_steps=max(1, min(30, body.max_steps)), reasoning=reasoning,
                                  temperature=min(cfg["temperature"], 0.7), max_tokens=cfg["max_tokens"],
                                  auto_approve=body.auto_approve, save=settings["save_conversations"]):
            yield sse(ev)

    return StreamingResponse(stream(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/agent/{rid}/approve")
def agent_approve(rid: str, body: ApproveBody):
    fut = agent.runs.approvals.get(rid, {}).get(body.call_id)
    if fut is None or fut.done():
        raise HTTPException(404, "nothing waiting for approval there")
    fut.set_result(body.allow)
    return {"ok": True}


@app.post("/api/agent/{rid}/auto")
def agent_auto(rid: str, body: AutoBody):
    if not agent.runs.live(rid):
        raise HTTPException(404, "that task isn't running")
    agent.runs.auto[rid] = body.auto_approve
    if body.auto_approve:  # approve whatever is already waiting
        for fut in list(agent.runs.approvals[rid].values()):
            if not fut.done():
                fut.set_result(True)
    return {"ok": True}


@app.post("/api/agent/{rid}/stop")
async def agent_stop(rid: str):
    if not agent.runs.live(rid):
        return {"stopped": False}
    agent.runs.stopping.add(rid)
    for fut in list(agent.runs.approvals[rid].values()):
        if not fut.done():
            fut.set_result(False)
    if rid in agent.runs.generating:
        await manager.stop_generation()
    return {"stopped": True}


@app.get("/api/agent/runs")
def agent_runs():
    return agent.list_runs()


@app.get("/api/agent/runs/{rid}")
def agent_get_run(rid: str):
    r = agent.get_run(rid)
    if r is None:
        raise HTTPException(404, "no such task")
    return r


@app.delete("/api/agent/runs/{rid}")
def agent_delete_run(rid: str):
    if not agent.delete_run(rid):
        raise HTTPException(404, "no such task")
    return {"deleted": rid}


# the workspace, for you to look at and tidy (the model only reaches it through the sandbox)
@app.get("/api/agent/files")
def agent_files():
    return sandbox.list_workspace()


@app.get("/api/agent/file")
def agent_file(path: str):
    try:
        p = sandbox.workspace_path(path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not p.is_file():
        raise HTTPException(404, "no such file")
    data = p.read_bytes()[:200_000]
    return {"path": path, "size": p.stat().st_size, "text": data.decode(errors="replace"),
            "truncated": p.stat().st_size > len(data)}


@app.delete("/api/agent/file")
def agent_delete_file(path: str):
    try:
        p = sandbox.workspace_path(path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not p.is_file():
        raise HTTPException(404, "no such file")
    p.unlink()
    return {"deleted": path}
