"""The two small CPU models, in their own process. Started and stopped by helpers.py.

    python -m server.aux_worker '{"threads": 6}'

- an embedding model (Qwen3-Embedding-0.6B): turns text into vectors, for search and memory
- a helper model (Qwen3.5-2B): short jobs such as chat titles and picking out facts to remember

The manager starts this with CUDA_VISIBLE_DEVICES="" so llama.cpp can't see the GPU: these
models never take VRAM from the main model.

JSON lines over stdin/stdout, one job at a time:
    in:  {"op": "embed", "id": "...", "texts": [...], "query": false}
         {"op": "complete", "id": "...", "system": "...", "examples": [[user, reply], ...], "prompt": "...",
          "max_tokens": 200, "temperature": 0.2}
         {"op": "shutdown"}
    out: {"event": "loading"} ... {"event": "ready", "load_seconds": 3.1, "dim": 1024}
         {"event": "result", "id": "...", "vectors": [[...]] | "text": "...", "seconds": 0.4, "tokens": 12}
         {"event": "error", "id": "...", "message": "..."}
"""

import json
import os
import sys
import time
import traceback

from server.registry import REPO

_proto = os.fdopen(os.dup(1), "w", buffering=1)  # see worker.py: the protocol owns the real stdout
os.dup2(2, 1)
sys.stdout = sys.stderr

EMBED_REPO, EMBED_FILE = "Qwen/Qwen3-Embedding-0.6B-GGUF", "Qwen3-Embedding-0.6B-Q8_0.gguf"
HELPER_REPO, HELPER_FILE = "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf"
# Qwen3-Embedding expects an instruction before a search query, and nothing before the texts searched.
QUERY_TASK = "Given a search query or a chat message, retrieve passages and facts relevant to it"


def send(**msg) -> None:
    _proto.write(json.dumps(msg, ensure_ascii=False) + "\n")
    _proto.flush()


def main() -> None:
    config = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    threads = int(config.get("threads", 6))
    send(event="loading", pid=os.getpid())
    t0 = time.time()
    try:
        sys.path.insert(0, str(REPO / "qwen4"))
        import qwen4_model  # loads the CUDA libraries llama.cpp was linked against, then llama_cpp
        from huggingface_hub import hf_hub_download
        llama_cpp = qwen4_model.llama_cpp

        embedder = llama_cpp.Llama(model_path=hf_hub_download(EMBED_REPO, EMBED_FILE), embedding=True,
                                   n_gpu_layers=0, n_ctx=2048, n_batch=2048, n_ubatch=2048,
                                   n_threads=threads, n_threads_batch=threads, verbose=False)
        helper = llama_cpp.Llama(model_path=hf_hub_download(HELPER_REPO, HELPER_FILE), n_gpu_layers=0,
                                 n_ctx=8192, n_batch=512, n_threads=threads, n_threads_batch=threads,
                                 verbose=False)
        dim = len(embedder.embed("test", normalize=True))
    except Exception as e:
        traceback.print_exc()
        send(event="error", message=f"{type(e).__name__}: {e}")
        return
    send(event="ready", load_seconds=round(time.time() - t0, 1), dim=dim, threads=threads)

    for line in sys.stdin:
        try:
            job = json.loads(line)
        except json.JSONDecodeError:
            continue
        op, jid = job.get("op"), job.get("id")
        if op == "shutdown":
            send(event="bye")
            return
        t = time.time()
        try:
            if op == "embed":
                texts = [f"Instruct: {QUERY_TASK}\nQuery: {x}" if job.get("query") else x
                         for x in job["texts"]]
                # one at a time: the Qwen3 embedder pools the last token of each sequence
                vectors = [embedder.embed(x[:6000], normalize=True, truncate=True) for x in texts]
                send(event="result", id=jid, vectors=vectors, seconds=round(time.time() - t, 3))
            elif op == "complete":
                prompt = ""
                if job.get("system"):
                    prompt += f"<|im_start|>system\n{job['system']}<|im_end|>\n"
                # earlier turns, e.g. worked examples, then the actual request
                for turn in job.get("examples", []):
                    prompt += (f"<|im_start|>user\n{turn[0]}<|im_end|>\n"
                               f"<|im_start|>assistant\n<think>\n\n</think>\n\n{turn[1]}<|im_end|>\n")
                # the empty think block switches Qwen3.5's reasoning off: these jobs want a direct answer
                prompt += f"<|im_start|>user\n{job['prompt']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                out = helper.create_completion(prompt, max_tokens=int(job.get("max_tokens", 200)),
                                               temperature=float(job.get("temperature", 0.2)),
                                               stop=["<|im_end|>", "<|endoftext|>"])
                send(event="result", id=jid, text=out["choices"][0]["text"].strip(),
                     tokens=out["usage"]["completion_tokens"], seconds=round(time.time() - t, 3))
            else:
                send(event="error", id=jid, message=f"unknown op {op!r}")
        except Exception as e:
            traceback.print_exc()
            send(event="error", id=jid, message=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
