"""One model, in its own process. Started and stopped by manager.py.

    python -m server.worker MODEL_ID '{"cpu_moe_layers": 26, ...}'

Talks JSON lines over stdin/stdout:
    in:  {"op": "generate", "id": "...", "messages": [...], "reasoning": "off", "temperature": 1.0, "max_tokens": 2048,
          "slot": "d:100.64.1.2" (optional: keep this conversation's saved state, see qwen4_model)}
         {"op": "prepare", "slot": "...", "messages": [...], "reasoning": "off"}   (read ahead, keep under slot)
         {"op": "drop_slot", "slot": "..."}
         {"op": "cancel", "id": "..."}
         {"op": "shutdown"}
    out: {"event": "loading"} ... {"event": "ready", "load_seconds": 23.1}
         {"event": "context", "id", "prompt_tokens", "budget", "window", "max_tokens", "dropped"}
         {"event": "token", "id", "kind": "reasoning"|"content", "text"}
         {"event": "done", "id", "stats": {...}, "cancelled": false}
         {"event": "error", "id"?, "message"}

Running each model in its own process means unloading is just ending the process: the
GPU driver then frees every byte it allocated, whatever the library did internally.
"""

import json
import os
import queue
import sys
import threading
import time
import traceback

from server.registry import MODELS, REPO

# The protocol owns the real stdout. Anything libraries print (including C code) goes to stderr,
# which the manager writes to a log file, so it can't corrupt the messages.
_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr
_write_lock = threading.Lock()


def send(**msg) -> None:
    with _write_lock:
        _proto.write(json.dumps(msg, ensure_ascii=False) + "\n")
        _proto.flush()


# ---- backends: load(config) -> object with
#   .fit(messages, reasoning, max_tokens) -> (messages that fit, prompt tokens, prompt budget, context window)
#   .generate(fitted messages, reasoning, temperature, max_tokens, stats) ----
class LlamaCppBackend:
    def __init__(self, config: dict, spec: dict):
        sys.path.insert(0, str(REPO / "qwen4"))
        import qwen4_model
        self.m = qwen4_model
        self.n_ctx = config["n_ctx"]
        repo = qwen4_model.ORIGINAL if spec.get("weights") == "original" else qwen4_model.ABLITERATED
        self.llm = qwen4_model.load(cpu_moe_layers=config["cpu_moe_layers"], n_ctx=config["n_ctx"], repo=repo)

    def fit(self, messages, reasoning, max_tokens):
        effort = reasoning if reasoning in self.m.EFFORTS else "off"
        budget = self.n_ctx - max_tokens  # the rest of the window is kept free for the reply
        fitted = self.m.fit_messages(self.llm, messages, budget, effort)
        return fitted, self.m.count_tokens(self.llm, fitted, effort), budget, self.n_ctx

    def generate(self, messages, reasoning, temperature, max_tokens, stats, slot=None):
        effort = reasoning if reasoning in self.m.EFFORTS else "off"
        return self.m.generate(self.llm, messages, effort=effort, max_tokens=max_tokens,
                               temperature=temperature, stats=stats, slot=slot)

    def prepare(self, slot, messages, reasoning):
        effort = reasoning if reasoning in self.m.EFFORTS else "off"
        return self.m.prepare_state(self.llm, slot, messages, effort)

    def drop(self, slot):
        self.m.drop_state(self.llm, slot)


class TransformersBackend:
    def __init__(self, config: dict, spec: dict):
        sys.path.insert(0, str(REPO / "qwen"))
        import qwen_model
        self.m = qwen_model
        self.max_context = config["max_context"]
        self.model, self.tok = qwen_model.load(bits=config["bits"])

    def fit(self, messages, reasoning, max_tokens):
        think = reasoning not in (None, "off")
        fitted = self.m.fit_messages(self.tok, messages, self.max_context, think)
        return fitted, self.m.count_tokens(self.tok, fitted, think), self.max_context, self.max_context + max_tokens

    def generate(self, messages, reasoning, temperature, max_tokens, stats, slot=None):
        think = reasoning not in (None, "off")
        return self.m.generate(self.model, self.tok, messages, think=think, max_new_tokens=max_tokens,
                               temperature=temperature, stats=stats)


BACKENDS = {"llamacpp": LlamaCppBackend, "transformers": TransformersBackend}


def main() -> None:
    model_id, config = sys.argv[1], json.loads(sys.argv[2])
    spec = MODELS[model_id]
    send(event="loading", pid=os.getpid())
    t0 = time.time()
    try:
        backend = BACKENDS[spec["backend"]](config, spec)
    except BaseException as e:
        traceback.print_exc()
        send(event="error", message=f"failed to load: {type(e).__name__}: {e}")
        sys.exit(1)
    send(event="ready", load_seconds=round(time.time() - t0, 1))

    # stdin is read on its own thread so a cancel can arrive mid-generation.
    jobs: queue.Queue = queue.Queue()
    cancelled: set[str] = set()

    def reader():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("op") == "cancel":
                cancelled.add(msg.get("id"))
            else:
                jobs.put(msg)
        jobs.put({"op": "shutdown"})  # manager went away

    threading.Thread(target=reader, daemon=True).start()

    while True:
        msg = jobs.get()
        if msg.get("op") == "shutdown":
            break
        if msg.get("op") == "drop_slot":
            if hasattr(backend, "drop"):
                backend.drop(msg["slot"])
            continue
        if msg.get("op") == "prepare":
            if hasattr(backend, "prepare"):
                try:
                    info = backend.prepare(msg["slot"], msg["messages"], msg.get("reasoning", "off"))
                    print(f"prepared slot {msg['slot']}: {info}", file=sys.stderr, flush=True)
                except Exception:
                    traceback.print_exc()
            continue
        if msg.get("op") != "generate":
            continue
        rid = msg["id"]
        stats: dict = {}
        start, first, n_pieces, was_cancelled = time.time(), None, 0, False
        try:
            max_tokens = int(msg.get("max_tokens") or 2048)
            fitted, prompt_tokens, budget, window = backend.fit(msg["messages"], msg.get("reasoning", "off"), max_tokens)
            send(event="context", id=rid, prompt_tokens=prompt_tokens, budget=budget, window=window,
                 max_tokens=max_tokens, dropped=len(msg["messages"]) - len(fitted))
            gen = backend.generate(fitted, msg.get("reasoning", "off"), msg.get("temperature"), max_tokens, stats,
                                   slot=msg.get("slot"))
            for kind, text in gen:
                if rid in cancelled:
                    was_cancelled = True
                    gen.close()  # stops the model generating and releases it
                    break
                first = first or time.time()
                n_pieces += 1
                send(event="token", id=rid, kind=kind, text=text)
        except Exception as e:
            traceback.print_exc()
            send(event="error", id=rid, message=f"{type(e).__name__}: {e}")
            continue
        end = time.time()
        tokens = stats.get("completion_tokens") or n_pieces
        gen_secs = end - (first or end)
        send(event="done", id=rid, cancelled=was_cancelled, stats={
            "prompt_tokens": stats.get("prompt_tokens"),
            "cache_prefix": stats.get("cache_prefix"), "cache_held": stats.get("cache_held"),
            "cache_diff": stats.get("cache_diff"),
            "cache_restored": stats.get("cache_restored"), "restore_ms": stats.get("restore_ms"),
            "completion_tokens": tokens,
            "ttft": round((first or end) - start, 3),
            "seconds": round(end - start, 2),
            # Measured the same way for every model: tokens after the first, over the time since it.
            "tokens_per_second": round((tokens - 1) / gen_secs, 1) if tokens > 1 and gen_secs > 0 else None,
        })
        cancelled.discard(rid)
    send(event="bye")


if __name__ == "__main__":
    main()
