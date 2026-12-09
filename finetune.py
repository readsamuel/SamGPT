"""Fine-tune a pretrained model to follow a conversation (chat SFT).

Starts from a pretrained checkpoint (e.g. out/small/best.pt) and trains on the
conversations written by prepare_chat.py. Only the assistant's replies count
towards the loss, so the model learns to answer rather than to ask.

Usage:
    python finetune.py configs/small_chat.py                  # ~1 epoch of smol-smoltalk
    python finetune.py configs/small_chat.py --max-steps 20   # quick check that it runs
    python finetune.py configs/small_chat.py --resume         # carry on from <out_dir>/ckpt.pt

Press Ctrl+C at any time: a checkpoint is saved, and --resume continues from it.
Then talk to it with: python chat.py out/small-chat
"""

import argparse
import csv
import math
import platform
import runpy
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from chat_format import END, get_encoder, prompt_tokens
from model import GPT, GPTConfig
from train import TrainConfig, lr_at, pick_device, save_atomic


@dataclass
class FinetuneConfig(TrainConfig):
    init_from: str = "out/small/best.pt"  # pretrained weights to start from
    data_dir: str = "data/chat"
    epochs: float = 1.0                    # used when max_steps is 0
    max_steps: int = 0
    sample_question: str = "What causes the seasons on Earth?"
    sample_tokens: int = 120


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="config file, e.g. configs/small_chat.py")
    parser.add_argument("--resume", action="store_true", help="continue from <out_dir>/ckpt.pt")
    parser.add_argument("--max-steps", type=int, default=None, help="override max_steps (for quick tests)")
    args = parser.parse_args()

    tc = FinetuneConfig(**runpy.run_path(args.config).get("train", {}))
    if args.max_steps is not None:
        tc.max_steps = args.max_steps
    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- device and precision (as in train.py) ----
    device = pick_device(tc.device)
    device_type = "cuda" if device.startswith("cuda") else device
    torch.manual_seed(tc.seed)
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device_type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = torch.autocast(device_type, dtype=torch.bfloat16) if use_bf16 else nullcontext()
    use_compile = tc.compile
    if use_compile == "auto":
        use_compile = device_type == "cuda" and platform.system() != "Windows"

    # ---- model: from our own checkpoint (resume) or the pretrained weights ----
    ckpt_path = out_dir / "ckpt.pt"
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"--resume given but {ckpt_path} doesn't exist")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    else:
        if not Path(tc.init_from).exists():
            raise SystemExit(f"{tc.init_from} not found: train a base model first (train.py)")
        ckpt = torch.load(tc.init_from, map_location=device, weights_only=False)
    mc = GPTConfig(**ckpt["model_config"])
    model = GPT(mc).to(device)
    model.load_state_dict(ckpt["model"])
    optimizer = model.configure_optimizer(tc.lr, tc.weight_decay, (tc.beta1, tc.beta2), device_type)
    step, best_val = 0, float("inf")
    if args.resume:
        optimizer.load_state_dict(ckpt["optimizer"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        print(f"resumed from step {step}")
    else:
        print(f"starting from {tc.init_from} (pretrained to step {ckpt.get('step', '?')})")
    del ckpt

    # ---- data ----
    data_dir = Path(tc.data_dir)
    T = mc.block_size
    starts = {}
    for split in ("train", "val"):
        if not (data_dir / f"{split}_tokens.bin").exists():
            raise SystemExit(f"{data_dir / f'{split}_tokens.bin'} not found: run prepare_chat.py first")
        n = len(np.memmap(data_dir / f"{split}_tokens.bin", dtype=np.uint16, mode="r"))
        s = np.load(data_dir / f"{split}_starts.npy")
        starts[split] = s[s <= n - T - 1]  # every window must fit in the file
    n_train = len(np.memmap(data_dir / "train_tokens.bin", dtype=np.uint16, mode="r"))

    def get_batch(split: str, gen: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Windows of block_size tokens, each starting at the beginning of a conversation.

        A short conversation is followed by the next ones in the same window (packing).
        Targets are -100 (ignored by the loss) except on assistant replies.
        """
        tokens = np.memmap(data_dir / f"{split}_tokens.bin", dtype=np.uint16, mode="r")
        mask = np.memmap(data_dir / f"{split}_mask.bin", dtype=np.uint8, mode="r")
        s = starts[split]
        xs, ys = [], []
        while len(xs) < tc.batch_size:
            i = int(s[torch.randint(len(s), (1,), generator=gen).item()])
            y = tokens[i + 1:i + 1 + T].astype(np.int64)
            y[mask[i + 1:i + 1 + T] == 0] = -100
            if (y != -100).any():  # a window with nothing to learn would give a NaN loss
                xs.append(tokens[i:i + T].astype(np.int64))
                ys.append(y)
        x, y = torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))
        if device_type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    tokens_per_step = tc.batch_size * T * tc.grad_accum
    if tc.max_steps <= 0:
        tc.max_steps = math.ceil(tc.epochs * n_train / tokens_per_step)

    raw_model = model
    if use_compile:
        print("compiling the model (takes a minute)...")
        model = torch.compile(model)

    print(f"device: {device} | bf16: {use_bf16} | compile: {bool(use_compile)}")
    print(f"parameters: {raw_model.num_params() / 1e6:.1f}M | train data: {n_train / 1e6:.0f}M tokens, "
          f"{len(starts['train']):,} conversations")
    print(f"tokens per step: {tokens_per_step:,} | {tc.max_steps:,} steps "
          f"= {tc.max_steps * tokens_per_step / n_train:.2f} epochs")

    enc = get_encoder()
    log_path = out_dir / "log.csv"
    if not log_path.exists():
        log_path.write_text("step,tokens,train_loss,val_loss,lr\n")

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        model.eval()
        losses = {}
        for split in ("train", "val"):
            # The same val windows every time, so evaluations are comparable.
            gen = torch.Generator().manual_seed(1234) if split == "val" else None
            total = 0.0
            for _ in range(tc.eval_steps):
                x, y = get_batch(split, gen)
                with autocast:
                    _, loss = model(x, y)
                total += loss.item()
            losses[split] = total / tc.eval_steps
        model.train()
        return losses

    @torch.no_grad()
    def sample() -> str:
        raw_model.eval()
        idx = torch.tensor([prompt_tokens([{"role": "user", "content": tc.sample_question}], enc)], device=device)
        with autocast:
            out = raw_model.generate(idx, tc.sample_tokens, stop_token=END)
        raw_model.train()
        reply = out[0, idx.shape[1]:].tolist()
        return enc.decode([t for t in reply if t < enc.n_vocab])

    def checkpoint() -> None:
        save_atomic({
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": asdict(mc),
            "train_config": asdict(tc),
            "step": step,
            "best_val": best_val,
        }, ckpt_path)

    # ---- training loop (as in train.py) ----
    start_step = step
    x, y = get_batch("train")
    t_last, step_last = time.time(), step
    loss_sum = torch.zeros((), device=device)
    try:
        while True:
            lr = lr_at(step, tc)
            for group in optimizer.param_groups:
                group["lr"] = lr

            is_last = step >= tc.max_steps
            if is_last or (step % tc.eval_interval == 0 and (step > start_step or step == 0)):
                losses = estimate_loss()
                print(f"step {step}: train {losses['train']:.4f} | val {losses['val']:.4f}")
                with log_path.open("a", newline="") as f:
                    csv.writer(f).writerow([step, step * tokens_per_step, f"{losses['train']:.4f}",
                                            f"{losses['val']:.4f}", f"{lr:.3e}"])
                print(f"  Q: {tc.sample_question}\n  A: {sample()!r}")
                if step > start_step:
                    if losses["val"] < best_val:
                        best_val = losses["val"]
                        save_atomic({"model": raw_model.state_dict(), "model_config": asdict(mc),
                                     "step": step, "val_loss": best_val, "chat": True}, out_dir / "best.pt")
                    checkpoint()
                    print(f"  saved checkpoint (best val {best_val:.4f})")
                t_last = time.time()
            if is_last:
                break

            for _ in range(tc.grad_accum):
                with autocast:
                    _, loss = model(x, y)
                    loss = loss / tc.grad_accum
                x, y = get_batch("train")
                loss.backward()
                loss_sum += loss.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % tc.log_interval == 0:
                train_loss = loss_sum.item() / (step - step_last)
                now = time.time()
                tok_s = (step - step_last) * tokens_per_step / (now - t_last)
                eta_min = (tc.max_steps - step) * tokens_per_step / tok_s / 60
                eta = f"{eta_min / 60:.1f}h" if eta_min >= 60 else f"{eta_min:.0f}min"
                mem = f" | mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB" if device_type == "cuda" else ""
                print(f"step {step}/{tc.max_steps} | loss {train_loss:.4f} | lr {lr:.2e} | "
                      f"grad norm {grad_norm.item():.2f} | {tok_s:,.0f} tok/s | eta {eta}{mem}")
                loss_sum.zero_()
                t_last, step_last = now, step
    except KeyboardInterrupt:
        if step > start_step:
            print(f"\ninterrupted: saving checkpoint at step {step}")
            checkpoint()
            print(f"run `python finetune.py {args.config} --resume` to continue")
        return

    print(f"done: best val loss {best_val:.4f}, weights in {out_dir / 'best.pt'}")
    print(f"talk to it with: python chat.py {out_dir}")


if __name__ == "__main__":
    main()
