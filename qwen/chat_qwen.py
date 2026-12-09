"""Chat with Qwen3.5-9B (an open 9B-parameter model) locally on a 12 GB GPU.

Loads the model itself each time it starts (~1 min). For instant replies and memory,
run serve_qwen.py once and chat with assistant.py instead.

Usage:
    python chat_qwen.py                                  # interactive: type, Enter to send
    python chat_qwen.py "Why is the sky blue?"           # one question, one answer
    python chat_qwen.py --think "What is 17 * 23?"       # reason step by step first (slower, better at maths/logic)
    python chat_qwen.py --system "Answer in one sentence."

Interactive commands: /reset clears the conversation, /think toggles thinking, /quit (or Ctrl+D) exits.
"""

import argparse
import time

import torch

import qwen_model

GREY, RESET = "\033[90m", "\033[0m"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--model", default=qwen_model.DEFAULT_MODEL, help="Hugging Face model id")
    parser.add_argument("--system", default=None, help="optional system message (instructions)")
    parser.add_argument("--think", action="store_true", help="let the model reason before answering")
    parser.add_argument("--tokens", type=int, default=None,
                        help="max tokens per reply (default 1024, or 4096 with --think)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="default: Qwen's recommendation, 0.7 (0.6 with --think)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--bits", type=int, choices=(4, 8, 16), default=4,
                        help="4 (~8 GB VRAM, default), 8 or 16 (needs ~20 GB)")
    args = parser.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    print(f"loading {args.model} in {args.bits}-bit...", flush=True)
    t0 = time.time()
    model, tokenizer = qwen_model.load(args.model, args.bits)
    print(f"loaded in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU\n", flush=True)

    think = args.think

    def reply(messages: list[dict]) -> str:
        stats: dict = {}
        answer, reasoning = [], False
        for kind, text in qwen_model.generate(model, tokenizer, messages, think=think,
                                              max_new_tokens=args.tokens, temperature=args.temperature,
                                              stats=stats):
            if kind == "reasoning":
                print(GREY + text + RESET, end="", flush=True)
                reasoning = True
                continue
            if reasoning:
                print("\n")
                reasoning = False
            print(text, end="", flush=True)
            answer.append(text)
        print(f"\n{GREY}[{stats['completion_tokens']} tokens in {stats['seconds']}s, "
              f"{stats['tokens_per_second']} tok/s]{RESET}")
        return "".join(answer).strip()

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
            think = not think
            print(f"(thinking {'on' if think else 'off'})\n")
            continue
        messages.append({"role": "user", "content": text})
        print("qwen> ", end="", flush=True)
        messages.append({"role": "assistant", "content": reply(messages)})
        print()


if __name__ == "__main__":
    main()
