"""Download smol-smoltalk and tokenize it for chat fine-tuning (finetune.py).

Writes to data/chat/, for each split (train, val):
    <split>_tokens.bin   uint16 token ids, conversations back to back
    <split>_mask.bin     uint8, 1 where the token is part of an assistant reply (trained on)
    <split>_starts.npy   int64 offset where each conversation begins

Examples:
    python prepare_chat.py                      # everything: ~460k train / 24k val conversations
    python prepare_chat.py --max-convs 5000     # quick test set
"""

import argparse
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset

from chat_format import ROLE_TOKENS, get_encoder, render, show

DATASET = "HuggingFaceTB/smol-smoltalk"


def write_split(rows, name: str, out: Path, enc, batch: int) -> None:
    tok_path, mask_path = out / f"{name}_tokens.tmp", out / f"{name}_mask.tmp"
    starts, total, skipped, start = [], 0, 0, time.time()
    with open(tok_path, "wb") as ft, open(mask_path, "wb") as fm:
        for b0 in range(0, len(rows), batch):
            chunk = rows[b0:b0 + batch]["messages"]
            texts = [m["content"] for conv in chunk for m in conv]
            encoded = enc.encode_ordinary_batch(texts, num_threads=8)
            k = 0
            for conv in chunk:
                ids = encoded[k:k + len(conv)]
                k += len(conv)
                if not any(m["role"] == "assistant" for m in conv) or any(m["role"] not in ROLE_TOKENS for m in conv):
                    skipped += 1
                    continue
                tokens, mask = render(conv, enc, ids)
                starts.append(total)
                ft.write(np.asarray(tokens, dtype=np.uint16).tobytes())
                fm.write(np.asarray(mask, dtype=np.uint8).tobytes())
                total += len(tokens)
            done = min(b0 + batch, len(rows))
            if done == len(rows) or (b0 // batch) % 20 == 0:
                print(f"{name}: {done:,}/{len(rows):,} conversations, {total / 1e6:.1f}M tokens "
                      f"({time.time() - start:.0f}s)", flush=True)
    tok_path.replace(out / f"{name}_tokens.bin")
    mask_path.replace(out / f"{name}_mask.bin")
    np.save(out / f"{name}_starts.npy", np.asarray(starts, dtype=np.int64))
    mask = np.memmap(out / f"{name}_mask.bin", dtype=np.uint8, mode="r")
    print(f"wrote {name}: {len(starts):,} conversations, {total:,} tokens, "
          f"{mask.mean():.0%} of them assistant replies (trained on), {skipped} skipped")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/chat"), help="output folder (default: data/chat)")
    parser.add_argument("--max-convs", type=int, default=None, help="limit training conversations (for testing)")
    parser.add_argument("--batch", type=int, default=2000, help="conversations tokenized per batch")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    enc = get_encoder()
    ds = load_dataset(DATASET)  # ~1 GB download, cached in ~/.cache/huggingface
    train, val = ds["train"].shuffle(seed=1337), ds["test"]
    if args.max_convs:
        train = train.select(range(min(args.max_convs, len(train))))
        val = val.select(range(min(max(args.max_convs // 20, 200), len(val))))

    tokens, _ = render(val[0]["messages"], enc)
    print("example conversation, as the model sees it:\n" + show(tokens, enc)[:600] + "\n")

    write_split(val, "val", args.out, enc, args.batch)
    write_split(train, "train", args.out, enc, args.batch)


if __name__ == "__main__":
    main()
