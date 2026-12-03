"""Train a GPT on the token files written by prepare.py.

Usage:
    python train.py configs/tiny.py            # quick end-to-end check (Mac or PC)
    python train.py configs/small.py           # ~51M params, overnight on an RTX 3060
    python train.py configs/gpt2.py            # ~124M params, ~2-3 days on an RTX 3060
    python train.py configs/small.py --resume  # carry on from out/small/ckpt.pt

Press Ctrl+C at any time: a checkpoint is saved, and --resume continues from it.
"""

import argparse
import csv
import math
import os
import platform
import runpy
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tiktoken
import torch

from model import GPT, GPTConfig


@dataclass
class TrainConfig:
    out_dir: str = "out"
    data_dir: str = "data"
    # Batch: tokens per optimizer step = batch_size * block_size * grad_accum.
    # If you run out of GPU memory, halve batch_size and double grad_accum.
    batch_size: int = 8
    grad_accum: int = 64
    max_steps: int = 5000
    # Optimizer and learning-rate schedule (linear warmup, then cosine decay to min_lr).
    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    # Evaluation, logging and checkpoints.
    eval_interval: int = 250
    eval_steps: int = 50
    log_interval: int = 10
    sample_prompt: str = "The most important thing to know about"
    sample_tokens: int = 60
    # System.
    device: str = "auto"         # auto, cuda, mps or cpu
    compile: str | bool = "auto"  # auto = on for CUDA outside Windows
    seed: int = 1337


def load_config(path: str) -> tuple[GPTConfig, TrainConfig]:
    """A config file is a Python file defining `model` and `train` dicts of overrides."""
    ns = runpy.run_path(path)
    return GPTConfig(**ns.get("model", {})), TrainConfig(**ns.get("train", {}))


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step: int, tc: TrainConfig) -> float:
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    progress = (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps)
    progress = min(progress, 1.0)
    return tc.min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (tc.lr - tc.min_lr)


def save_atomic(obj: dict, path: Path) -> None:
    """Write to a temp file first, so a crash mid-save can't corrupt the checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="config file, e.g. configs/tiny.py")
    parser.add_argument("--resume", action="store_true", help="continue from <out_dir>/ckpt.pt")
    args = parser.parse_args()

    mc, tc = load_config(args.config)
    out_dir = Path(tc.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- device and precision ----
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

    # ---- data ----
    data_dir = Path(tc.data_dir)
    for split in ("train", "val"):
        if not (data_dir / f"{split}.bin").exists():
            raise SystemExit(f"{data_dir / f'{split}.bin'} not found: run prepare.py first (see README)")

    def get_batch(split: str) -> tuple[torch.Tensor, torch.Tensor]:
        # Re-open the memmap each call; keeping one open slowly leaks memory.
        data = np.memmap(data_dir / f"{split}.bin", dtype=np.uint16, mode="r")
        ix = torch.randint(len(data) - mc.block_size - 1, (tc.batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + mc.block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + mc.block_size].astype(np.int64)) for i in ix])
        if device_type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    # ---- model and optimizer ----
    ckpt = None
    if args.resume:
        ckpt_path = out_dir / "ckpt.pt"
        if not ckpt_path.exists():
            raise SystemExit(f"--resume given but {ckpt_path} doesn't exist")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt["model_config"] != asdict(mc):
            raise SystemExit("the config's model settings differ from the checkpoint's: can't resume")

    model = GPT(mc).to(device)
    optimizer = model.configure_optimizer(tc.lr, tc.weight_decay, (tc.beta1, tc.beta2), device_type)
    step, best_val = 0, float("inf")
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step, best_val = ckpt["step"], ckpt["best_val"]
        del ckpt
        if step >= tc.max_steps:
            raise SystemExit(f"this run already finished at step {step}: "
                             f"raise max_steps in {args.config} to train for longer")
        print(f"resumed from step {step}")

    raw_model = model  # un-compiled handle, used for saving and sampling
    if use_compile:
        print("compiling the model (takes a minute)...")
        model = torch.compile(model)

    tokens_per_step = tc.batch_size * mc.block_size * tc.grad_accum
    print(f"device: {device} | bf16: {use_bf16} | compile: {bool(use_compile)}")
    print(f"parameters: {raw_model.num_params() / 1e6:.1f}M")
    print(f"tokens per step: {tokens_per_step:,} | total: {tokens_per_step * tc.max_steps / 1e9:.2f}B "
          f"over {tc.max_steps:,} steps")

    enc = tiktoken.get_encoding("gpt2")
    log_path = out_dir / "log.csv"
    if not log_path.exists():
        log_path.write_text("step,tokens,train_loss,val_loss,lr\n")

    @torch.no_grad()
    def estimate_loss() -> dict[str, float]:
        model.eval()
        losses = {}
        for split in ("train", "val"):
            total = 0.0
            for _ in range(tc.eval_steps):
                x, y = get_batch(split)
                with autocast:
                    _, loss = model(x, y)
                total += loss.item()
            losses[split] = total / tc.eval_steps
        model.train()
        return losses

    @torch.no_grad()
    def sample() -> str:
        raw_model.eval()
        idx = torch.tensor([enc.encode_ordinary(tc.sample_prompt)], device=device)
        with autocast:
            out = raw_model.generate(idx, tc.sample_tokens, stop_token=enc.eot_token)
        raw_model.train()
        return enc.decode([t for t in out[0].tolist() if t < enc.n_vocab])

    def checkpoint() -> None:
        save_atomic({
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": asdict(mc),
            "train_config": asdict(tc),
            "step": step,
            "best_val": best_val,
        }, out_dir / "ckpt.pt")

    # ---- training loop ----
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
                print(f"  sample: {sample()!r}")
                if step > start_step:
                    if losses["val"] < best_val:
                        best_val = losses["val"]
                        # Weights only: what sample.py loads. Much smaller than ckpt.pt.
                        save_atomic({"model": raw_model.state_dict(), "model_config": asdict(mc),
                                     "step": step, "val_loss": best_val}, out_dir / "best.pt")
                    checkpoint()
                    print(f"  saved checkpoint (best val {best_val:.4f})")
                t_last = time.time()  # don't count eval time in the throughput
            if is_last:
                break

            for _ in range(tc.grad_accum):
                with autocast:
                    _, loss = model(x, y)
                    loss = loss / tc.grad_accum
                x, y = get_batch("train")  # fetch the next batch while the GPU works
                loss.backward()
                loss_sum += loss.detach()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            if step % tc.log_interval == 0:
                train_loss = loss_sum.item() / (step - step_last)  # .item() waits for the GPU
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
            print(f"run `python train.py {args.config} --resume` to continue")
        return

    print(f"done: best val loss {best_val:.4f}, weights in {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
