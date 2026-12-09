"""Generate text from a trained model.

Usage:
    python sample.py out/small "Photosynthesis is"
    python sample.py out/small "Once upon a time" --tokens 200 --temperature 0.7 -n 3

Loads <out_dir>/best.pt (lowest validation loss), or ckpt.pt if there's no best.pt.
This is a base model: it continues text rather than following instructions.
"""

import argparse
from pathlib import Path

import tiktoken
import torch

from model import GPT, GPTConfig
from train import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir", type=Path, help="training output folder, e.g. out/small")
    parser.add_argument("prompt", help="text for the model to continue")
    parser.add_argument("--tokens", type=int, default=150, help="max tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="lower = safer, higher = more varied")
    parser.add_argument("--top-k", type=int, default=50, help="sample only from the k likeliest tokens")
    parser.add_argument("-n", type=int, default=1, help="number of samples")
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
    model = GPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {path} (step {ckpt['step']})\n")

    if args.seed is not None:
        torch.manual_seed(args.seed)
    enc = tiktoken.get_encoding("gpt2")
    idx = torch.tensor([enc.encode_ordinary(args.prompt)] * args.n, device=device)
    out = model.generate(idx, args.tokens, args.temperature, args.top_k)
    for i, row in enumerate(out.tolist()):
        # Stop at the first end-of-text token after the prompt.
        gen = row[idx.shape[1]:]
        if enc.eot_token in gen:
            gen = gen[:gen.index(enc.eot_token)]
        text = args.prompt + enc.decode([t for t in gen if t < enc.n_vocab])
        print(f"--- sample {i + 1} ---\n{text}\n")


if __name__ == "__main__":
    main()
