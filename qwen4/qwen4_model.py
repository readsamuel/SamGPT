"""Load Huihui-Qwen4-35B-A3B-abliterated (GGUF, 4-bit) with llama-cpp-python and stream replies.

The model is a 35B-parameter mixture of experts: each token only uses 8 of the 256
experts in each layer (~3B parameters), but all of them must be held in memory, ~35 GB
at 4-bit. On a 12 GB GPU the expert weights of the first `cpu_moe_layers` layers are kept
in system RAM (and run on the CPU) and everything else goes on the GPU, like llama.cpp's
--n-cpu-moe option.

    llm = load()
    for kind, text in generate(llm, messages, effort="off"):
        ...   # kind is "reasoning" (inside <think>...</think>) or "content" (the answer)
"""

import codecs
import ctypes
import glob
import re
import threading
import time
from collections.abc import Iterator

import jinja2.sandbox


def _preload_cuda() -> None:
    """llama.cpp was built against the CUDA libraries pip installed (nvidia/cu13/lib), which
    aren't on the system library path: load them first so llama.cpp can find them."""
    try:
        import nvidia
    except ImportError:
        return
    for root in nvidia.__path__:
        for name in ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13"):
            for path in glob.glob(f"{root}/cu13/lib/{name}"):
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


_preload_cuda()
import llama_cpp  # noqa: E402  (after the CUDA libraries are loaded)
import llama_cpp.llama_cpp as llama_lib  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from qwen4_paths import ABLITERATED, DEFAULT_QUANT, ORIGINAL, subdir  # noqa: E402

REPO = ABLITERATED
DEFAULT_CPU_MOE_LAYERS = 26   # of 40 (measured best on the 3060: ~34 tok/s); lower = more experts on the GPU = faster, but needs more VRAM
EFFORTS = ("off", "low", "high", "xhigh")  # how much the model reasons before answering

# Qwen's recommended sampling for Qwen4 (generation_config.json).
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, repeat_penalty=1.0)

gpu_lock = threading.Lock()  # one generation at a time


def model_path(quant: str = DEFAULT_QUANT, repo: str = REPO) -> str:
    """The first .gguf file of the downloaded quantisation (llama.cpp finds the other parts itself)."""
    folder = subdir(repo, quant)
    try:
        root = snapshot_download(repo, allow_patterns=[f"{folder}/*"], local_files_only=True)
    except Exception:
        root = ""
    parts = sorted(glob.glob(f"{root}/{folder}/*.gguf")) if root else []
    if not parts:
        flag = " --original" if repo == ORIGINAL else ""
        raise SystemExit(f"{quant} isn't downloaded yet: run  python download.py{flag} --quant {quant}")
    return parts[0]


# ---- keeping some experts in RAM ----
_keepalive = []  # ctypes objects llama.cpp points to; must outlive the model


def _cpu_moe_overrides(layers: int):
    """A NULL-terminated C array telling llama.cpp to put the expert tensors of layers
    0..layers-1 in CPU memory. (llama-cpp-python doesn't expose this, so it's built here.)"""
    if layers <= 0:
        return None
    from llama_cpp._ggml import libggml
    libggml.ggml_backend_dev_by_type.restype = ctypes.c_void_p
    libggml.ggml_backend_dev_by_type.argtypes = [ctypes.c_int]
    libggml.ggml_backend_dev_buffer_type.restype = ctypes.c_void_p
    libggml.ggml_backend_dev_buffer_type.argtypes = [ctypes.c_void_p]
    GGML_BACKEND_DEVICE_TYPE_CPU = 0
    cpu_buft = libggml.ggml_backend_dev_buffer_type(libggml.ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))
    if not cpu_buft:
        raise RuntimeError("couldn't find llama.cpp's CPU backend")
    ids = "|".join(str(i) for i in range(layers))
    pattern = f"^blk\\.({ids})\\.ffn_(up|down|gate|gate_up)_(ch)?exps".encode()

    class Override(ctypes.Structure):
        _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]

    arr = (Override * 2)(Override(pattern, cpu_buft), Override(None, None))
    _keepalive.extend([pattern, arr])
    return ctypes.cast(arr, ctypes.c_void_p)


def load(quant: str = DEFAULT_QUANT, cpu_moe_layers: int = DEFAULT_CPU_MOE_LAYERS, n_ctx: int = 16384,
         verbose: bool = False, repo: str = REPO) -> llama_cpp.Llama:
    path = model_path(quant, repo)
    overrides = _cpu_moe_overrides(cpu_moe_layers)
    default_params = llama_lib.llama_model_default_params

    def params_with_overrides():
        p = default_params()
        if overrides is not None:
            p.tensor_buft_overrides = overrides
        return p

    llama_lib.llama_model_default_params = params_with_overrides  # read once, inside Llama()
    try:
        llm = llama_cpp.Llama(model_path=path, n_gpu_layers=-1, n_ctx=n_ctx, n_batch=1024, n_ubatch=1024,
                              flash_attn=True, use_mmap=True, verbose=verbose)
    finally:
        llama_lib.llama_model_default_params = default_params
    llm._chat_template = _compile_template(llm.metadata.get("tokenizer.chat_template", ""))
    return llm


# ---- chat template ----
def _compile_template(source: str) -> jinja2.Template:
    if not source:
        raise SystemExit("this GGUF has no chat template")
    # {% generation %} marks assistant text for training masks: a transformers extension, not needed here.
    source = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", source)
    env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                       extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    env.globals.update(raise_exception=raise_exception,
                       strftime_now=lambda fmt: time.strftime(fmt))
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False: __import__("json").dumps(
        x, indent=indent, ensure_ascii=ensure_ascii)
    return env.from_string(source)


def render(llm, messages: list[dict], effort: str = "off", tools: list | None = None) -> str:
    return llm._chat_template.render(messages=messages, tools=tools, add_generation_prompt=True,
                                     reasoning_effort=effort, bos_token="", eos_token="<|im_end|>")


def count_tokens(llm, messages: list[dict], effort: str = "off") -> int:
    return len(llm.tokenize(render(llm, messages, effort).encode(), add_bos=False, special=True))


def fit_messages(llm, messages: list[dict], max_tokens: int, effort: str = "off") -> list[dict]:
    """Drop the oldest turns (keeping any system message and the latest message) until the prompt fits."""
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    turns = messages[len(system):]
    while len(turns) > 1 and count_tokens(llm, system + turns, effort) > max_tokens:
        turns = turns[1:]
    return system + turns


# ---- generation ----
def generate(llm, messages: list[dict], effort: str = "off", max_tokens: int | None = None,
             temperature: float | None = None, seed: int | None = None,
             stats: dict | None = None) -> Iterator[tuple[str, str]]:
    """Stream a reply as ("reasoning" | "content", text) pieces."""
    if effort not in EFFORTS:
        raise ValueError(f"effort must be one of {EFFORTS}")
    max_tokens = max_tokens or (1024 if effort == "off" else 8192)
    sampling = dict(SAMPLING, **({"temperature": temperature} if temperature is not None else {}))
    stop = {llm.token_eos()} | {t for name in ("<|im_end|>", "<|endoftext|>")
                                for t in llm.tokenize(name.encode(), add_bos=False, special=True)[:1]}
    with gpu_lock:
        prompt = llm.tokenize(render(llm, messages, effort).encode(), add_bos=False, special=True)
        # how much of the previous prompt + reply (llama.cpp's saved state) this prompt starts with
        held = list(llm._input_ids[:llm.n_tokens])
        same = next((k for k, (x, y) in enumerate(zip(held, prompt)) if x != y), min(len(held), len(prompt)))
        if stats is not None:
            stats.update(cache_prefix=same, cache_held=len(held))
            if same < len(held):   # where it stopped matching, for debugging
                stats["cache_diff"] = [llm.detokenize(held[max(0, same - 3):same + 4], special=True).decode(errors="replace"),
                                       llm.detokenize(prompt[max(0, same - 3):same + 4], special=True).decode(errors="replace")]
        if seed is not None:
            llm.set_seed(seed)
        start, first, n = time.time(), None, 0
        # Token by token rather than create_completion(), which drops special tokens from the text,
        # and in Qwen4 "<think>" and "</think>" are special tokens.
        tokens = llm.generate(prompt, temp=sampling["temperature"], top_p=sampling["top_p"], top_k=sampling["top_k"],
                              min_p=sampling["min_p"], repeat_penalty=sampling["repeat_penalty"])
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")  # a character can span tokens
        # The prompt ends with "<think>" (or "<think></think>" when effort is off).
        kind, pending, lead = ("content" if effort == "off" else "reasoning"), "", True
        for token in tokens:
            if token in stop or n >= max_tokens:
                break
            n += 1
            first = first or time.time()
            pending += decoder.decode(llm.detokenize([token], special=True))
            if kind == "reasoning" and "</think>" in pending:
                before, pending = pending.split("</think>", 1)
                if before:
                    yield "reasoning", before
                kind = "content"
            cut = len(pending) - (8 if kind == "reasoning" else 0)  # a "</think>" may be split across pieces
            if cut > 0:
                out, pending = pending[:cut], pending[cut:]
                if kind == "content" and lead:  # drop blank lines before the answer
                    out = out.lstrip("\n")
                    lead = not out
                if out:
                    yield kind, out
        if pending:
            yield kind, pending.lstrip("\n") if kind == "content" and lead else pending
    if stats is not None:
        end = time.time()
        gen_secs = end - (first or end)
        stats.update(prompt_tokens=len(prompt), completion_tokens=n,
                     prompt_seconds=round((first or end) - start, 2),
                     tokens_per_second=round((n - 1) / gen_secs, 1) if n > 1 and gen_secs > 0 else None)


def complete(llm, messages: list[dict], **kwargs) -> str:
    """The whole answer as one string (reasoning dropped)."""
    return "".join(t for k, t in generate(llm, messages, **kwargs) if k == "content").strip()
