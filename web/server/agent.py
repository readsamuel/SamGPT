"""Agent mode: the loaded model works on a task step by step, calling tools that run in the sandbox.

Each step is one reply from the model. If the reply contains tool calls (Qwen's <tool_call> format),
the server runs them in the sandbox (sandbox.py), sends back the results, and asks for the next step;
a reply without tool calls is the answer. Running code waits for the person's approval unless they've
turned on auto-approve for the task.

What a model may touch is decided here, from the registry, and enforced by the sandbox's mounts:
abliterated (uncensored) models only ever get the read-only sandbox. Nothing in the request, the
prompt or the model's output can change that.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from pathlib import Path
from typing import AsyncIterator

from server import webtools, sandbox, store

RUNS = store.DATA / "agent" / "runs"
RUNS.mkdir(parents=True, exist_ok=True)
LAST_STEP = ("\n\nYou've used all your steps. Don't call any more tools: write your final answer to the task now, "
             "from what you've found so far (say what's left undone, if anything).")
TO_MODEL_CHARS = 6000          # tool output sent back to the model (the page gets more)
APPROVAL_TIMEOUT_S = 15 * 60


def sandbox_mode(spec: dict) -> str:
    """Only a model registered explicitly as not abliterated may write to the workspace."""
    return "workspace" if spec.get("uncensored") is False else "read-only"


# ---- tools ----
def tools_for(mode: str) -> list[dict]:
    """The sandbox tools, plus the web tools for models that may use the web. Both depend only on the
    registry: "workspace" mode and web access are both for models registered as not abliterated."""
    where = ("/work is the user's agent workspace and you can create and change files there; /scratch is "
             "temporary." if mode == "workspace" else
             "/work is the user's agent workspace and is READ-ONLY for you; write only under /scratch (or /tmp), "
             "which is in memory and deleted when the task ends.")
    return [
        {"name": "run_python", "needs_approval": True,
         "description": "Run a Python 3 script in an isolated sandbox with no network and no access to the "
                        f"user's files. numpy and the standard library are available. Print what you need to see. "
                        f"{where} Each run is a fresh process: save to files to keep things between runs. "
                        f"Time limit {sandbox.TIMEOUT_S}s.",
         "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "The script"}},
                        "required": ["code"]}},
        {"name": "run_shell", "needs_approval": True,
         "description": f"Run a bash command in the same sandbox (coreutils, grep, sed, awk, python). {where} "
                        "No network, no package installs.",
         "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
        {"name": "list_files", "needs_approval": False,
         "description": "List files under a folder in the sandbox, with sizes.",
         "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Default /work"}}}},
        {"name": "read_file", "needs_approval": False,
         "description": "Read a text file in the sandbox (first 20,000 characters).",
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
        {"name": "write_file", "needs_approval": True,
         "description": "Create or overwrite a text file. " + where,
         "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                        "required": ["path", "content"]}},
    ] + ([{"name": s["function"]["name"], "needs_approval": False, "web": True,
           "description": s["function"]["description"] + " Runs on the server, not in the sandbox: only the text "
                          "comes back.", "parameters": s["function"]["parameters"]}
          for s in webtools.schemas()] if mode == "workspace" else [])


LIST_PY = r'''
import os, sys
root = sys.argv[1]
n = 0
for d, dirs, files in os.walk(root):
    dirs.sort()
    for f in sorted(files):
        p = os.path.join(d, f)
        try: size = os.path.getsize(p)
        except OSError: size = -1
        print(f"{size:>10}  {p}")
        n += 1
        if n >= 300: print("… more files not shown"); sys.exit()
if n == 0: print(f"(no files under {root})")
'''
READ_PY = "import sys; sys.stdout.write(open(sys.argv[1], errors='replace').read(20000))"
WRITE_PY = ("import sys, os; p = sys.argv[1]; d = os.path.dirname(p); d and os.makedirs(d, exist_ok=True); "
            "n = open(p, 'w').write(sys.stdin.read()); print(f'wrote {n} characters to {p}')")


async def run_tool(mode: str, run_id: str, name: str, args: dict) -> dict:
    """Every file or code tool, even reading, runs inside the sandbox, so its mounts decide what's reachable.
    Web tools run on the server (webtools: public internet only) and only for models allowed the web."""
    if name in webtools.TOOLS and mode == "workspace":
        r = await webtools.run(name, args)
        return {"exit_code": 0 if r["ok"] else 1, "output": r["text"], "seconds": r.get("seconds", 0),
                "timed_out": False, "truncated": False, "sources": r.get("sources", [])}
    if name == "run_python":
        return await sandbox.run(mode, run_id, ["python", "-"], stdin=str(args.get("code", "")))
    if name == "run_shell":
        return await sandbox.run(mode, run_id, ["bash", "-c", str(args.get("command", ""))])
    if name == "list_files":
        return await sandbox.run(mode, run_id, ["python", "-c", LIST_PY, str(args.get("path") or "/work")])
    if name == "read_file":
        return await sandbox.run(mode, run_id, ["python", "-c", READ_PY, str(args.get("path", ""))])
    if name == "write_file":
        return await sandbox.run(mode, run_id, ["python", "-c", WRITE_PY, str(args.get("path", ""))],
                                 stdin=str(args.get("content", "")))
    return {"exit_code": None, "output": f"unknown tool {name!r}", "seconds": 0, "timed_out": False, "truncated": False}


# ---- reading the model's tool calls ----
CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
XML_FN = re.compile(r"<function=([\w-]+)>(.*?)(?:</function>|$)", re.S)
XML_PARAM = re.compile(r"<parameter=([\w-]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_calls(text: str) -> list[dict]:
    """Tool calls in a reply: JSON inside <tool_call> (Qwen's usual format), or the XML function style."""
    calls = []
    for m in CALL.finditer(text):
        body = m.group(1).strip()
        call = None
        try:
            obj = json.loads(body[body.index("{"):body.rindex("}") + 1])
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            call = {"name": str(obj.get("name", "")), "arguments": args if isinstance(args, dict) else {}}
        except (ValueError, AttributeError):
            fn = XML_FN.search(body)
            if fn:
                call = {"name": fn.group(1), "arguments": {k: v for k, v in XML_PARAM.findall(fn.group(2))}}
        calls.append(call or {"name": "", "arguments": {}, "error": "couldn't read this tool call"})
    return calls


def visible(text: str) -> str:
    """A reply without its tool calls, for the transcript."""
    return CALL.sub("", text).strip()


def system_prompt(identity: str, mode: str, task: str) -> str:
    tools = "\n".join(json.dumps({"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")}},
                                 ensure_ascii=False) for t in tools_for(mode))
    rules = (
        "You are working as an agent: you can run tools to get the task done, step by step.\n"
        "- Think about what's needed, then call a tool. You'll get its output back and can call more.\n"
        "- Prefer checking things by running code over guessing. Fix errors and retry when something fails.\n"
        "- Keep each step focused. Briefly say what you're about to do before a tool call.\n"
        "- The person may decline a tool call; then find another way or explain what you need.\n"
        "- When you're done, reply WITHOUT any tool call: give the final answer clearly, with any results, "
        "and mention files you created.\n"
        + ("- You can look things up on the internet with web_search, read_webpage and weather. They run outside the "
         "sandbox, so code you run still has no internet: fetch with the tools, then pass what you need into code. "
         "Never put the user's personal details into a search.\n" if mode == "workspace" else "")
        + f"- The sandbox has no internet and none of the user's personal files. "
        + ("You may change files in /work." if mode == "workspace" else
           "You can't change any file on the user's computer: /work is read-only, and /scratch and /tmp are "
           "wiped when the task ends, so put results in your final answer.")
    )
    return (f"{identity}\n\n{rules}\n\nThe task you're working on:\n{task}\n\n"
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
            "<args-json-object>}\n</tool_call>")


def tool_response(name: str, result: dict) -> str:
    out = result["output"]
    if len(out) > TO_MODEL_CHARS:
        out = out[:TO_MODEL_CHARS // 2] + "\n…[cut]…\n" + out[-TO_MODEL_CHARS // 2:]
    status = ("declined by the user" if result.get("denied") else "timed out" if result.get("timed_out")
              else f"exit code {result.get('exit_code')}")
    return f"<tool_response>\n[{name}: {status}]\n{out}\n</tool_response>"


# ---- live runs ----
class Runs:
    def __init__(self) -> None:
        self.approvals: dict[str, dict[str, asyncio.Future]] = {}
        self.stopping: set[str] = set()
        self.generating: set[str] = set()
        self.auto: dict[str, bool] = {}

    def live(self, rid: str) -> bool:
        return rid in self.approvals


runs = Runs()


async def run(manager, *, rid: str, model_id: str, spec: dict, identity: str, task: str, max_steps: int,
              reasoning: str, temperature: float | None, max_tokens: int, auto_approve: bool,
              save: bool) -> AsyncIterator[dict]:
    mode = sandbox_mode(spec)
    runs.approvals[rid] = {}
    runs.auto[rid] = auto_approve
    tools = {t["name"]: t for t in tools_for(mode)}
    msgs: list[dict] = [{"role": "user", "content": task}]
    log: list[dict] = []
    answer: str | None = None
    reason = "steps"
    record = {"id": rid, "title": " ".join(task.split())[:80], "task": task, "model": model_id, "mode": mode,
              "created": time.time()}
    try:
        yield {"type": "start", "run_id": rid, "model": model_id, "mode": mode,
               "tools": [{"name": t["name"], "needs_approval": t["needs_approval"]} for t in tools.values()]}
        for step in range(max_steps):
            if rid in runs.stopping:
                reason = "stopped"
                break
            last = step == max_steps - 1
            sys_prompt = system_prompt(identity, mode, task)
            if last:
                sys_prompt += "\n\nThis is your last step: don't call any tools; give your final answer now."
            yield {"type": "step", "index": step, "last": last}
            text, thinking, stats, cancelled, failed, cut = [], [], None, False, False, False
            runs.generating.add(rid)
            try:
                prompt = [{"role": "system", "content": sys_prompt}] + msgs
                if last and len(msgs) > 1:  # said in the last message too: models heed that more than the system prompt
                    prompt[-1] = {**prompt[-1], "content": prompt[-1]["content"] + LAST_STEP}
                async for ev in manager.generate(model_id, prompt, reasoning, temperature, max_tokens):
                    if ev["type"] == "content":
                        text.append(ev["text"])
                        # the model sometimes carries on and imagines the tool's output: stop it there
                        if not cut and "<tool_response>" in "".join(text[-40:]):
                            cut = True
                            await manager.stop_generation()
                    elif ev["type"] == "reasoning":
                        thinking.append(ev["text"])
                    elif ev["type"] == "done":
                        stats, cancelled = ev["stats"], ev["cancelled"] and not cut
                    elif ev["type"] == "error":
                        failed = True
                    yield ev
            finally:
                runs.generating.discard(rid)
            raw = "".join(text)
            if "<tool_response>" in raw:
                raw = raw[:raw.index("<tool_response>")]
            raw = raw.strip()
            entry = {"kind": "step", "content": raw, "reasoning": "".join(thinking).strip(), "stats": stats,
                     "t": time.time(), "calls": []}
            log.append(entry)
            if failed:
                reason = "error"
                break
            if cancelled or rid in runs.stopping:
                reason = "stopped"
                break
            calls = [] if last else parse_calls(raw)
            if not calls:
                answer = visible(raw)
                if not answer:  # still only tool calls on the last step: nothing to show as an answer
                    answer = None
                    reason = "steps"
                    break
                entry["answer"] = True
                yield {"type": "answer", "text": answer}
                reason = "answered"
                break
            msgs.append({"role": "assistant", "content": raw})
            responses = []
            for call in calls[:6]:
                cid = uuid.uuid4().hex[:8]
                name, args = call["name"], call["arguments"]
                tool = tools.get(name)
                needs = bool(tool and tool["needs_approval"] and not runs.auto.get(rid))
                rec = {"id": cid, "name": name, "arguments": args}
                entry["calls"].append(rec)
                yield {"type": "tool_call", "call_id": cid, "name": name, "arguments": args, "needs_approval": needs}
                if not tool:
                    result = {"exit_code": None, "output": call.get("error") or f"there's no tool called {name!r}; "
                              f"use one of: {', '.join(tools)}", "seconds": 0}
                else:
                    allowed = True
                    if needs:
                        fut = asyncio.get_running_loop().create_future()
                        runs.approvals[rid][cid] = fut
                        try:
                            allowed = await asyncio.wait_for(fut, APPROVAL_TIMEOUT_S)
                        except asyncio.TimeoutError:
                            allowed = False
                        finally:
                            runs.approvals[rid].pop(cid, None)
                        if rid in runs.stopping:
                            allowed = False
                    if allowed:
                        yield {"type": "tool_running", "call_id": cid}
                        result = await run_tool(mode, rid, name, args)
                    else:
                        result = {"exit_code": None, "output": "The user declined to run this.", "seconds": 0,
                                  "denied": True}
                rec["result"] = result
                yield {"type": "tool_result", "call_id": cid, **result}
                responses.append(tool_response(name, result))
                if rid in runs.stopping:
                    break
            msgs.append({"role": "user", "content": "\n".join(responses)})
            if rid in runs.stopping:
                reason = "stopped"
                break
        yield {"type": "end", "reason": reason}
    except (asyncio.CancelledError, GeneratorExit):
        reason = "closed"
        raise
    finally:
        for fut in runs.approvals.pop(rid, {}).values():
            if not fut.done():
                fut.set_result(False)
        runs.stopping.discard(rid)
        runs.auto.pop(rid, None)
        sandbox.drop_scratch(rid)
        if save and log:
            store._write_json(RUNS / f"{rid}.json", {**record, "log": log, "answer": answer, "reason": reason,
                                                      "updated": time.time()})
        n = sum(len(e["calls"]) for e in log)
        store.log_event("agent", f"Agent task finished after {len(log)} steps and {n} tool calls ({reason}, "
                                 f"{mode} sandbox)", model=model_id)


# ---- saved runs ----
def _path(rid: str) -> Path:
    return RUNS / f"{Path(rid).name}.json"


def list_runs() -> list[dict]:
    out = []
    for f in RUNS.glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except ValueError:
            continue
        out.append({"id": r["id"], "title": r["title"], "model": r["model"], "mode": r["mode"],
                    "updated": r.get("updated", 0), "steps": len(r["log"]),
                    "calls": sum(len(e["calls"]) for e in r["log"]), "answered": r.get("answer") is not None})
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
