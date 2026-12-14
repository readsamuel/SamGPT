"""Chat with Huihui-Qwen4-35B-A3B-abliterated locally (4-bit GGUF via llama-cpp-python).

Loads the model itself each time it starts. Download it first with download.py.

Usage:
    python chat_qwen4.py                                 # interactive: type, Enter to send
    python chat_qwen4.py "Why is the sky blue?"          # one question, one answer
    python chat_qwen4.py --effort high "What is 17 * 23?"   # reason first (slower, better at maths/logic)
    python chat_qwen4.py --system "Answer in one sentence."

Interactive commands: /reset clears the conversation, /effort off|low|high|xhigh sets how much
it reasons, /quit (or Ctrl+D) exits.

This is an "abliterated" model: its refusals have been removed, so it will answer things the
official Qwen models decline. Check what it says.
"""

import argparse
import time

import qwen4_model

GREY, RESET = "\033[90m", "\033[0m"


def reply(llm, messages: list[dict], args) -> str:
    stats: dict = {}
    answer, reasoning = [], False
    for kind, text in qwen4_model.generate(llm, messages, effort=args.effort, max_tokens=args.tokens,
                                           temperature=args.temperature, seed=args.seed, stats=stats):
        if kind == "reasoning":
            print(GREY + text + RESET, end="", flush=True)
            reasoning = True
        else:
            if reasoning:
                print("\n")
                reasoning = False
            print(text, end="", flush=True)
            answer.append(text)
    speed = f"{stats['tokens_per_second']} tok/s, " if stats.get("tokens_per_second") else ""
    print(f"\n{GREY}[{stats['completion_tokens']} tokens, {speed}"
          f"prompt {stats['prompt_tokens']} tokens in {stats['prompt_seconds']}s]{RESET}")
    return "".join(answer).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--system", default=None, help="optional system message (instructions)")
    parser.add_argument("--effort", choices=qwen4_model.EFFORTS, default="off",
                        help="how much to reason before answering (default off)")
    parser.add_argument("--tokens", type=int, default=None, help="max tokens per reply (default 1024, 8192 when reasoning)")
    parser.add_argument("--temperature", type=float, default=None, help="default: Qwen's recommendation, 1.0")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--quant", default=qwen4_model.DEFAULT_QUANT)
    parser.add_argument("--original", action="store_true", help="Qwen's original model rather than the abliterated one")
    parser.add_argument("--cpu-moe-layers", type=int, default=qwen4_model.DEFAULT_CPU_MOE_LAYERS,
                        help=f"layers whose experts stay in RAM (default {qwen4_model.DEFAULT_CPU_MOE_LAYERS} of 40); "
                             "fewer is faster but needs more VRAM")
    parser.add_argument("--ctx", type=int, default=16384, help="context length in tokens (default 16384)")
    parser.add_argument("--verbose", action="store_true", help="show llama.cpp's loading log")
    args = parser.parse_args()

    repo = qwen4_model.ORIGINAL if args.original else qwen4_model.ABLITERATED
    print(f"loading {repo} ({args.quant})...", flush=True)
    t0 = time.time()
    llm = qwen4_model.load(args.quant, args.cpu_moe_layers, args.ctx, args.verbose, repo=repo)
    print(f"loaded in {time.time() - t0:.0f}s\n", flush=True)

    system = [{"role": "system", "content": args.system}] if args.system else []
    if args.question:
        reply(llm, system + [{"role": "user", "content": args.question}], args)
        return

    print(f"{GREY}/reset, /effort off|low|high|xhigh (now {args.effort}), /quit{RESET}\n")
    history: list[dict] = []
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            history = []
            print("(conversation cleared)\n")
            continue
        if text.startswith("/effort"):
            level = text.split(maxsplit=1)[1].strip() if " " in text else ""
            if level in qwen4_model.EFFORTS:
                args.effort = level
            print(f"(reasoning effort: {args.effort})\n")
            continue
        history.append({"role": "user", "content": text})
        messages = qwen4_model.fit_messages(llm, system + history, args.ctx - (args.tokens or 8192), args.effort)
        print("qwen4> ", end="", flush=True)
        try:
            history.append({"role": "assistant", "content": reply(llm, messages, args)})
        except KeyboardInterrupt:
            print("\n(stopped)")
            history.pop()
        print()


if __name__ == "__main__":
    main()
