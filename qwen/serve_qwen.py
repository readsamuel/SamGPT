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
    POST /assistant/chat                     {"message", "conversation_id"?, "think"?}: streamed (SSE) reply
                                             with memory and a saved conversation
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
from memory import Memory

STATE: dict = {}  # model, tokenizer, memory, args: set in main()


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

    # ---- assistant chat (memory + saved conversations) ----
    def assistant_chat(self, body: dict) -> None:
        model, tok, mem, args = STATE["model"], STATE["tokenizer"], STATE["memory"], STATE["args"]
        text = (body.get("message") or "").strip()
        if not text:
            return self.send_json({"error": "empty message"}, 400)
        think = bool(body.get("think", False))
        convo = mem.load_conversation(body.get("conversation_id") or mem.new_conversation())
        convo["messages"].append({"role": "user", "content": text})
        prompt = [{"role": "system", "content": mem.system_prompt()}] + convo["messages"]
        prompt = qwen_model.fit_messages(tok, prompt, args.max_context, think)

        self.start_stream()
        sse(self, {"type": "start", "conversation_id": convo["id"]})
        stats: dict = {}
        answer = []
        for kind, piece in qwen_model.generate(model, tok, prompt, think=think, stats=stats):
            if kind == "content":
                answer.append(piece)
            sse(self, {"type": kind, "text": piece})
        convo["messages"].append({"role": "assistant", "content": "".join(answer).strip()})
        mem.save_conversation(convo)
        sse(self, {"type": "done", "stats": stats})

        # Afterwards, look for lasting facts in what the user said (the reply is already shown).
        if args.auto_memory:
            try:
                reply = qwen_model.complete(model, tok, mem.extraction_messages(text), temperature=0,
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
    args = parser.parse_args()

    print(f"loading {args.model} in {args.bits}-bit...", flush=True)
    t0 = time.time()
    model, tokenizer = qwen_model.load(args.model, args.bits)
    print(f"loaded in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU", flush=True)
    STATE.update(model=model, tokenizer=tokenizer, memory=Memory(args.data), args=args)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"serving on http://{args.host}:{args.port} (memory in {args.data}/)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopping")


if __name__ == "__main__":
    main()
