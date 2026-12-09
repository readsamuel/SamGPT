"""Talk to a chat fine-tuned model (from finetune.py).

Usage:
    python chat.py out/small-chat                              # interactive: type, Enter to send
    python chat.py out/small-chat "What causes the seasons?"  # one question, one answer
    python chat.py out/small-chat --system "Answer in one sentence."

Interactive commands: /reset clears the conversation, /quit (or Ctrl+D) exits.
The conversation is remembered, so you can ask follow-ups; the oldest turns are
dropped once it no longer fits in the model's context.
"""

import argparse
from pathlib import Path

import torch

from chat_format import ASSISTANT, END, USER, get_encoder, prompt_tokens
from model import GPT, GPTConfig
from train import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path, help="fine-tuned output folder, e.g. out/small-chat")
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--system", default=None, help="optional system message (instructions)")
    parser.add_argument("--tokens", type=int, default=300, help="max tokens per reply")
    parser.add_argument("--temperature", type=float, default=0.7, help="lower = safer, higher = more varied")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    path = args.out_dir / "best.pt"
    if not path.exists():
        path = args.out_dir / "ckpt.pt"
    if not path.exists():
        raise SystemExit(f"no best.pt or ckpt.pt in {args.out_dir}")
    device = pick_device(args.device)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if not ckpt.get("chat") and "init_from" not in ckpt.get("train_config", {}):
        print("warning: this looks like a base model, not a chat model: run finetune.py first\n")
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    if args.seed is not None:
        torch.manual_seed(args.seed)
    enc = get_encoder()
    block = model.cfg.block_size

    def reply(messages: list[dict]) -> str:
        # Drop the oldest exchanges until the prompt leaves room for the answer.
        keep_system = messages[:1] if messages and messages[0]["role"] == "system" else []
        turns = messages[len(keep_system):]
        while True:
            ids = prompt_tokens(keep_system + turns, enc)
            if len(ids) + args.tokens <= block or len(turns) <= 1:
                break
            turns = turns[2:]
        ids = ids[-(block - args.tokens):] if len(ids) + args.tokens > block else ids
        idx = torch.tensor([ids], device=device)
        out = model.generate(idx, args.tokens, args.temperature, args.top_k, stop_token=END)
        new = out[0, len(ids):].tolist()
        for stop in (END, USER, ASSISTANT):  # stop at the end of its turn
            if stop in new:
                new = new[:new.index(stop)]
        return enc.decode([t for t in new if t < enc.n_vocab]).strip()

    messages = [{"role": "system", "content": args.system}] if args.system else []
    if args.question:
        messages.append({"role": "user", "content": args.question})
        print(reply(messages))
        return

    print(f"loaded {path} (step {ckpt['step']}). /reset to start over, /quit to exit.\n")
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
        messages.append({"role": "user", "content": text})
        answer = reply(messages)
        messages.append({"role": "assistant", "content": answer})
        print(f"bot> {answer}\n")


if __name__ == "__main__":
    main()
