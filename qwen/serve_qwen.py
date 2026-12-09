"""Keep Qwen3.5-9B loaded on the GPU and serve it over HTTP, with assistant memory.

Load once, answer instantly: run this in the background (tmux) and talk to it with
assistant.py, or any OpenAI-compatible tool.

Usage:
    python serve_qwen.py                     # http://127.0.0.1:8000 (only reachable on this machine)
    python serve_qwen.py --port 8001 --no-auto-memory

Endpoints:
    GET  /health                             model, VRAM, status
    POST /v1/chat/completions                OpenAI-compatible chat (stateless; "stream": true supported)
    GET  /v1/models
    POST /assistant/chat                     {"message", "conversation_id"?, "think"?, "tools"?}: streamed
                                             (SSE) reply with memory, web tools and a saved conversation
    GET  /assistant/memory                   remembered facts
    POST /assistant/memory                   {"text"}: remember a fact
    DELETE /assistant/memory/<id>            forget a fact
    GET  /assistant/conversations            recent conversations
    GET  /assistant/conversations/<id>       one conversation in full
    GET  /assistant/search?q=...             keyword search over past conversations
"""

import argparse
import json
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import torch

import qwen_model
import relevance
import tools
from memory import Memory

STATE: dict = {}  # model, tokenizer, memory, args: set in main()


class ToolCallHider:
    """Passes streamed answer text through, but holds back everything from "<tool_call>" on.

    The tool-call tags are ordinary text to the tokenizer, so they arrive in the stream;
    a few characters are held back in case a chunk ends partway through the tag.
    """
    TAG = "<tool_call>"

    def __init__(self):
        self.buf, self.hit, self.started_round = "", False, False

    def feed(self, text: str) -> str:
        if self.hit:
            return ""
        self.buf += text
        i = self.buf.find(self.TAG)
        if i != -1:
            out, self.buf, self.hit = self.buf[:i].rstrip(), "", True
            return out
        keep = next((k for k in range(min(len(self.TAG) - 1, len(self.buf)), 0, -1)
                     if self.buf.endswith(self.TAG[:k])), 0)
        out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.hit else self.buf), ""
        return out


def sse(handler: BaseHTTPRequestHandler, obj) -> None:
    """Send one server-sent event. Raises BrokenPipeError if the client has gone."""
    data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    handler.wfile.write(f"data: {data}\n\n".encode())
    handler.wfile.flush()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # one request per connection; streams end when the connection closes

    def log_message(self, fmt, *args) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % args}", flush=True)

    # ---- helpers ----
    def send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    # ---- routing ----
    def do_GET(self) -> None:
        url = urlparse(self.path)
        mem: Memory = STATE["memory"]
        if url.path == "/health":
            self.send_json({"status": "ok", "model": STATE["args"].model,
                            "vram_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                            "busy": qwen_model.gpu_lock.locked()})
        elif url.path == "/v1/models":
            self.send_json({"object": "list", "data": [{"id": STATE["args"].model, "object": "model"}]})
        elif url.path == "/assistant/memory":
            self.send_json({"facts": mem.facts()})
        elif url.path == "/assistant/conversations":
            self.send_json({"conversations": mem.list_conversations()})
        elif url.path.startswith("/assistant/conversations/"):
            self.send_json(mem.load_conversation(url.path.rsplit("/", 1)[-1]))
        elif url.path == "/assistant/search":
            q = parse_qs(url.query).get("q", [""])[0]
            self.send_json({"results": mem.search_conversations(q)})
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self.read_json()
        except json.JSONDecodeError:
            return self.send_json({"error": "invalid JSON"}, 400)
        try:
            if path == "/v1/chat/completions":
                self.openai_chat(body)
            elif path == "/assistant/chat":
                self.assistant_chat(body)
            elif path == "/assistant/memory":
                fact = STATE["memory"].add_fact(body.get("text", ""))
                self.send_json({"added": fact})
            else:
                self.send_json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            print("client disconnected; generation stopped", flush=True)

    def do_DELETE(self) -> None:
        path = urlparse(self.path).path
        if path.startswith("/assistant/memory/") and path.rsplit("/", 1)[-1].isdigit():
            self.send_json({"removed": STATE["memory"].remove_fact(int(path.rsplit("/", 1)[-1]))})
        else:
            self.send_json({"error": "not found"}, 404)

    # ---- OpenAI-compatible chat (no memory) ----
    def openai_chat(self, body: dict) -> None:
        model, tok, args = STATE["model"], STATE["tokenizer"], STATE["args"]
        think = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking", False))
        messages = qwen_model.fit_messages(tok, body.get("messages", []), args.max_context, think)
        gen = dict(think=think, max_new_tokens=body.get("max_tokens"), temperature=body.get("temperature"))
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
        stats: dict = {}
        if body.get("stream"):
            self.start_stream()
            for kind, text in qwen_model.generate(model, tok, messages, stats=stats, **gen):
                field = "reasoning_content" if kind == "reasoning" else "content"
                sse(self, {"id": cid, "object": "chat.completion.chunk", "created": created, "model": args.model,
                           "choices": [{"index": 0, "delta": {field: text}, "finish_reason": None}]})
            sse(self, {"id": cid, "object": "chat.completion.chunk", "created": created, "model": args.model,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            sse(self, "[DONE]")
            return
        parts = {"reasoning": [], "content": []}
        for kind, text in qwen_model.generate(model, tok, messages, stats=stats, **gen):
            parts[kind].append(text)
        message = {"role": "assistant", "content": "".join(parts["content"]).strip()}
        if parts["reasoning"]:
            message["reasoning_content"] = "".join(parts["reasoning"]).strip()
        self.send_json({"id": cid, "object": "chat.completion", "created": created, "model": args.model,
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": stats.get("prompt_tokens"),
                                  "completion_tokens": stats.get("completion_tokens")}})

    # ---- assistant chat (memory + saved conversations + tools) ----
    def assistant_chat(self, body: dict) -> None:
        model, tok, mem, args = STATE["model"], STATE["tokenizer"], STATE["memory"], STATE["args"]
        text = (body.get("message") or "").strip()
        if not text:
            return self.send_json({"error": "empty message"}, 400)
        think = bool(body.get("think", False))
        use_tools = args.tools and body.get("tools", True)
        schemas = tools.TOOL_SCHEMAS if use_tools else None
        convo = mem.load_conversation(body.get("conversation_id") or mem.new_conversation())
        convo["messages"].append({"role": "user", "content": text})
        # Pick the facts to include using this message and the previous one (for follow-ups like "what about her?").
        earlier = [m["content"] for m in convo["messages"][:-1] if m["role"] == "user"][-1:]
        facts = mem.select_facts("\n".join(earlier + [text]), args.max_facts)
        print(f"using {len(facts)} of {len(mem.facts())} remembered facts", flush=True)
        system = mem.system_prompt(facts=facts) + ("\n\n" + tools.TOOL_GUIDANCE if use_tools else "")
        prompt = [{"role": "system", "content": system}] + convo["messages"]
        prompt = qwen_model.fit_messages(tok, prompt, args.max_context, think, schemas)

        self.start_stream()
        sse(self, {"type": "start", "conversation_id": convo["id"]})
        totals = {"prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "tool_calls": 0,
                  "facts_used": len(facts), "facts_total": len(mem.facts())}
        answer: list[str] = []
        # Generate; if the model asks for tools, run them, add the results and generate again.
        for round_no in range(args.max_tool_rounds + 1):
            stats: dict = {}
            raw, hide = [], ToolCallHider()
            last_round = round_no == args.max_tool_rounds
            for kind, piece in qwen_model.generate(model, tok, prompt, think=think, stats=stats, tools=schemas):
                if kind == "reasoning":
                    sse(self, {"type": "reasoning", "text": piece})
                    continue
                raw.append(piece)
                shown = hide.feed(piece) if use_tools else piece
                if shown:
                    if answer and not hide.started_round:
                        shown = "\n\n" + shown.lstrip("\n")  # separate from text before an earlier tool call
                    hide.started_round = True
                    answer.append(shown)
                    sse(self, {"type": "content", "text": shown})
            if tail := hide.flush():
                answer.append(tail)
                sse(self, {"type": "content", "text": tail})
            for key in ("prompt_tokens", "completion_tokens", "seconds"):
                totals[key] += stats.get(key, 0)
            before, calls = tools.parse_tool_calls("".join(raw)) if use_tools else ("", [])
            if not calls or last_round:
                break
            prompt.append({"role": "assistant", "content": before, "tool_calls": [
                {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]})
            for call in calls:
                sse(self, {"type": "tool", "name": call["name"], "arguments": call["arguments"],
                           "description": tools.describe(call["name"], call["arguments"])})
                t0 = time.time()
                result = tools.run_tool(call["name"], call["arguments"])
                print(f"tool {call['name']} {json.dumps(call['arguments'], ensure_ascii=False)} -> "
                      f"{len(result)} chars in {time.time() - t0:.1f}s", flush=True)
                sse(self, {"type": "tool_result", "name": call["name"], "chars": len(result),
                           "error": result.startswith("Error:")})
                prompt.append({"role": "tool", "content": result})
                totals["tool_calls"] += 1
        totals["seconds"] = round(totals["seconds"], 2)
        totals["tokens_per_second"] = round(totals["completion_tokens"] / max(totals["seconds"], 1e-6), 1)
        convo["messages"].append({"role": "assistant", "content": "".join(answer).strip()})
        mem.save_conversation(convo)
        sse(self, {"type": "done", "stats": totals})

        # Afterwards, look for lasting facts in what the user said (the reply is already shown).
        if args.auto_memory:
            try:
                reply = qwen_model.complete(model, tok, mem.extraction_messages(text, args.max_facts), temperature=0,
                                            max_new_tokens=200)
                added = [f for f in (mem.add_fact(s) for s in mem.parse_facts(reply)) if f]
            except Exception:
                traceback.print_exc()
                added = []
            sse(self, {"type": "remembered", "facts": added})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = only this machine (default)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=qwen_model.DEFAULT_MODEL)
    parser.add_argument("--bits", type=int, choices=(4, 8, 16), default=4)
    parser.add_argument("--data", default="data", help="where memory is stored (default: data/)")
    parser.add_argument("--max-context", type=int, default=16384,
                        help="max prompt tokens; older turns are dropped beyond this")
    parser.add_argument("--no-auto-memory", dest="auto_memory", action="store_false",
                        help="don't extract facts from messages automatically")
    parser.add_argument("--max-facts", type=int, default=30,
                        help="most remembered facts per prompt; beyond this the most relevant are picked (0 = all)")
    parser.add_argument("--embed-model", default=relevance.DEFAULT_EMBED_MODEL,
                        help="small embedding model that scores facts for relevance (runs on the CPU)")
    parser.add_argument("--no-tools", dest="tools", action="store_false",
                        help="don't let the assistant search the web")
    parser.add_argument("--max-tool-rounds", type=int, default=4,
                        help="most rounds of tool calls per message (default 4)")
    args = parser.parse_args()

    print(f"loading {args.model} in {args.bits}-bit...", flush=True)
    t0 = time.time()
    model, tokenizer = qwen_model.load(args.model, args.bits)
    print(f"loaded in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU", flush=True)
    try:
        ranker = relevance.FactRanker(args.embed_model)
    except Exception as e:  # e.g. offline on first run: fall back to the newest facts
        print(f"couldn't load {args.embed_model} ({e}); over --max-facts, the newest facts will be used", flush=True)
        ranker = None
    STATE.update(model=model, tokenizer=tokenizer, memory=Memory(args.data, ranker), args=args)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port} (memory in {args.data}/)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping")


if __name__ == "__main__":
    main()
