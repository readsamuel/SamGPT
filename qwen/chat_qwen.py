"""Chat with Qwen3.5-9B (an open 9B-parameter model) on a 12 GB GPU, for comparison with SamGPT.

The full model is ~19 GB in bf16, so it's loaded in 4-bit (NF4) with bitsandbytes:
about 7 GB of VRAM. The first run downloads it into ~/.cache/huggingface.

Usage:
    python chat_qwen.py                                  # interactive: type, Enter to send
    python chat_qwen.py "Why is the sky blue?"           # one question, one answer
    python chat_qwen.py --think "What is 17 * 23?"       # reason step by step first (slower, better at maths/logic)
    python chat_qwen.py --system "Answer in one sentence."

Interactive commands: /reset clears the conversation, /think toggles thinking, /quit (or Ctrl+D) exits.
Needs: pip install transformers accelerate bitsandbytes
"""

import argparse
import re
import threading
import time

import torch
from transformers import (AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig,
                          TextIteratorStreamer)

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
GREY, RESET = "\033[90m", "\033[0m"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    parser.add_argument("--system", default=None, help="optional system message (instructions)")
    parser.add_argument("--think", action="store_true", help="let the model reason before answering")
    parser.add_argument("--tokens", type=int, default=None,
                        help="max tokens per reply (default 1024, or 4096 with --think)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="default: Qwen's recommendation, 0.7 (0.6 with --think)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bits", type=int, choices=(4, 8, 16), default=4,
                        help="4 (~7 GB VRAM, default), 8 (~11 GB) or 16 (needs ~20 GB)")
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    print(f"loading {args.model} in {args.bits}-bit...", flush=True)
    t0 = time.time()
    quant = None
    if args.bits == 4:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    elif args.bits == 8:
        quant = BitsAndBytesConfig(load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, quantization_config=quant, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    vram = torch.cuda.memory_allocated() / 1e9
    print(f"loaded in {time.time() - t0:.0f}s, {vram:.1f} GB on the GPU\n", flush=True)

    state = {"think": args.think}

    def reply(messages: list[dict]) -> str:
        think = state["think"]
        # Qwen's own chat template: <|im_start|>role\n...<|im_end|>, then <|im_start|>assistant\n
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=think,
                                            return_tensors="pt", return_dict=True).to("cuda")
        # Qwen's recommended sampling settings for each mode.
        temperature = args.temperature if args.temperature is not None else (0.6 if think else 0.7)
        top_p = 0.95 if think else 0.8
        max_new = args.tokens or (4096 if think else 1024)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen = dict(**ids, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                   top_p=top_p, top_k=20, streamer=streamer)
        thread = threading.Thread(target=model.generate, kwargs=gen)
        start = time.time()
        thread.start()

        # Stream the reply; show the reasoning (inside <think>...</think>) in grey.
        text, shown, in_think = "", 0, think
        if in_think:
            print(GREY, end="", flush=True)
        for chunk in streamer:
            text += chunk
            visible = text[shown:]
            if in_think and "</think>" in visible:
                before, after = visible.split("</think>", 1)
                print(before.replace("<think>", "") + RESET, end="", flush=True)
                print(after.lstrip("\n"), end="", flush=True)
                in_think, shown = False, len(text)
            elif not in_think or "<" not in visible[-8:]:  # hold back a possible partial </think>
                print(visible.replace("<think>", ""), end="", flush=True)
                shown = len(text)
        if in_think:
            print(RESET, end="")
        thread.join()
        n_tokens = len(tokenizer(text, add_special_tokens=False).input_ids)
        secs = time.time() - start
        print(f"\n{GREY}[{n_tokens} tokens in {secs:.1f}s, {n_tokens / secs:.1f} tok/s]{RESET}")
        # Keep only the final answer in the history, as Qwen's template expects.
        return re.sub(r"(?s)^.*?</think>", "", text).strip()

    messages = [{"role": "system", "content": args.system}] if args.system else []
    if args.question:
        messages.append({"role": "user", "content": args.question})
        reply(messages)
        return

    print("/reset to start over, /think to toggle thinking, /quit to exit.\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            messages = messages[:1] if args.system else []
            print("(conversation cleared)\n")
            continue
        if text == "/think":
            state["think"] = not state["think"]
            print(f"(thinking {'on' if state['think'] else 'off'})\n")
            continue
        messages.append({"role": "user", "content": text})
        print("qwen> ", end="", flush=True)
        answer = reply(messages)
        messages.append({"role": "assistant", "content": answer})
        print()


if __name__ == "__main__":
    main()
