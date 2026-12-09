"""Load Qwen3.5-9B once and generate streamed replies. Shared by chat_qwen.py and serve_qwen.py.

    model, tokenizer = load()
    for kind, text in generate(model, tokenizer, messages, think=False):
        ...   # kind is "reasoning" (inside <think>...</think>) or "content" (the answer)
"""

import threading
import time
from collections.abc import Iterator

import torch
from transformers import (AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig,
                          StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer)

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"

# One GPU, one generation at a time: callers on other threads wait their turn.
gpu_lock = threading.Lock()


def load(model_id: str = DEFAULT_MODEL, bits: int = 4):
    """Load the model onto the GPU, compressing it to 4-bit (NF4) or 8-bit as it loads."""
    quant = None
    if bits == 4:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    elif bits == 8:
        quant = BitsAndBytesConfig(load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, quantization_config=quant, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    return model, tokenizer


def stop_ids(tokenizer) -> list[int]:
    """Tokens that end a reply. The repo has no generation_config.json, so list them explicitly."""
    ids = {tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return sorted(i for i in ids if i is not None and i >= 0)


def count_tokens(tokenizer, messages: list[dict], think: bool = False, tools: list | None = None) -> int:
    ids = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                        enable_thinking=think, tokenize=True)
    return len(ids["input_ids"] if isinstance(ids, dict) else ids)


def fit_messages(tokenizer, messages: list[dict], max_tokens: int, think: bool = False,
                 tools: list | None = None) -> list[dict]:
    """Drop the oldest turns (keeping any system message and the latest message) until the prompt fits."""
    system = messages[:1] if messages and messages[0]["role"] == "system" else []
    turns = messages[len(system):]
    while len(turns) > 1 and count_tokens(tokenizer, system + turns, think, tools) > max_tokens:
        turns = turns[1:]
    return system + turns


class _StopFlag(StoppingCriteria):
    """Lets the caller stop generation early (e.g. when a client disconnects)."""

    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        return self.event.is_set()


def generate(model, tokenizer, messages: list[dict], think: bool = False, max_new_tokens: int | None = None,
             temperature: float | None = None, stats: dict | None = None,
             tools: list | None = None) -> Iterator[tuple[str, str]]:
    """Stream a reply as ("reasoning" | "content", text) pieces, using Qwen's recommended sampling.

    Holds gpu_lock for the whole generation, and stops generating if the caller stops
    reading. If `stats` is given, it's filled with prompt_tokens, completion_tokens,
    seconds and tokens_per_second at the end. `tools` (JSON schemas) are described to the
    model in the system prompt; it may then reply with <tool_call> blocks (see tools.py).
    """
    temperature = temperature if temperature is not None else (0.6 if think else 0.7)
    top_p = 0.95 if think else 0.8
    max_new_tokens = max_new_tokens or (4096 if think else 1024)
    with gpu_lock:
        inputs = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                               enable_thinking=think, return_tensors="pt", return_dict=True).to(model.device)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        stop = threading.Event()
        kwargs = dict(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                      temperature=max(temperature, 1e-5), top_p=top_p, top_k=20,
                      eos_token_id=stop_ids(tokenizer), pad_token_id=tokenizer.pad_token_id,
                      streamer=streamer, stopping_criteria=StoppingCriteriaList([_StopFlag(stop)]))
        start, collected = time.time(), []
        thread = threading.Thread(target=model.generate, kwargs=kwargs)
        thread.start()
        try:
            yield from _split_thinking(streamer, think, collected)
        finally:
            # Runs on normal completion and when the caller stops early: either way the
            # GPU is only released once model.generate has really finished.
            stop.set()
            thread.join()
        if stats is not None:
            secs = time.time() - start
            n = len(tokenizer("".join(collected), add_special_tokens=False).input_ids)
            stats.update(prompt_tokens=int(inputs["input_ids"].shape[1]), completion_tokens=n,
                         seconds=round(secs, 2), tokens_per_second=round(n / max(secs, 1e-6), 1))


def _split_thinking(streamer, think: bool, collected: list) -> Iterator[tuple[str, str]]:
    """Turn raw text chunks into ("reasoning" | "content", text), splitting at </think>."""
    # With thinking on, the chat template opens <think>, so the reply starts as reasoning.
    kind, pending, lead = ("reasoning" if think else "content"), "", True
    for chunk in streamer:
        collected.append(chunk)
        pending += chunk
        if kind == "reasoning" and "</think>" in pending:
            before, pending = pending.split("</think>", 1)
            if before.replace("<think>", ""):
                yield "reasoning", before.replace("<think>", "")
            kind = "content"
        # While reasoning, hold back the last 8 characters: they may be a partial "</think>".
        cut = len(pending) - (8 if kind == "reasoning" else 0)
        if cut > 0:
            out, pending = pending[:cut], pending[cut:]
            if kind == "reasoning":
                out = out.replace("<think>", "")
            elif lead:  # drop the blank lines between </think> and the answer
                out = out.lstrip("\n")
                lead = not out
            if out:
                yield kind, out
    if pending:
        yield kind, pending.replace("<think>", "") if kind == "reasoning" else (pending.lstrip("\n") if lead else pending)


def complete(model, tokenizer, messages: list[dict], **kwargs) -> str:
    """The whole answer as one string (reasoning dropped)."""
    return "".join(text for kind, text in generate(model, tokenizer, messages, **kwargs) if kind == "content").strip()
