"""Download FineWeb-Edu and tokenize it into data/train.bin and data/val.bin.

The .bin files are flat arrays of uint16 GPT-2 token ids, with an
end-of-text token between documents. train.py reads them with numpy.memmap,
so they never need to fit in memory.

Examples:
    python prepare.py --tokens 5_000_000        # quick test set for the Mac
    python prepare.py --tokens 1_000_000_000    # for configs/small.py
    python prepare.py --tokens 2_600_000_000    # for configs/gpt2.py
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset

DATASET = "HuggingFaceFW/fineweb-edu"
SUBSET = "sample-10BT"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, required=True, help="number of training tokens to write")
    parser.add_argument("--val-tokens", type=int, default=None,
                        help="validation tokens (default: 1%% of --tokens, between 100k and 10M)")
    parser.add_argument("--out", type=Path, default=Path("data"), help="output folder (default: data)")
    parser.add_argument("--batch-docs", type=int, default=1024, help="documents tokenized per batch")
    args = parser.parse_args()

    val_tokens = args.val_tokens or min(max(args.tokens // 100, 100_000), 10_000_000)
    args.out.mkdir(parents=True, exist_ok=True)

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    ds = load_dataset(DATASET, name=SUBSET, split="train", streaming=True)

    # The first documents go to validation, the rest to training.
    targets = [("val", val_tokens), ("train", args.tokens)]
    split_name, split_target = targets.pop(0)
    out_file = open(args.out / f"{split_name}.tmp", "wb")
    written = 0
    total_written = 0
    start = time.time()
    last_report = start

    def batches():
        batch = []
        for row in ds:
            batch.append(row["text"])
            if len(batch) == args.batch_docs:
                yield batch
                batch = []
        if batch:
            yield batch

    try:
        for texts in batches():
            for ids in enc.encode_ordinary_batch(texts, num_threads=8):
                ids.append(eot)
                arr = np.asarray(ids, dtype=np.uint16)
                remaining = split_target - written
                if len(arr) >= remaining:
                    # Finish this split (truncating the last document) and move on.
                    out_file.write(arr[:remaining].tobytes())
                    out_file.close()
                    (args.out / f"{split_name}.tmp").replace(args.out / f"{split_name}.bin")
                    total_written += remaining
                    print(f"wrote {split_name}.bin: {split_target:,} tokens")
                    if not targets:
                        print(f"done in {time.time() - start:.0f}s", flush=True)
                        # The streaming download keeps background threads alive when we stop
                        # reading early, which would stop Python exiting. Both files are
                        # closed and renamed, so exit immediately.
                        os._exit(0)
                    split_name, split_target = targets.pop(0)
                    out_file = open(args.out / f"{split_name}.tmp", "wb")
                    written = 0
                else:
                    out_file.write(arr.tobytes())
                    written += len(arr)
                    total_written += len(arr)

            now = time.time()
            if now - last_report > 10:
                goal = val_tokens + args.tokens
                rate = total_written / (now - start)
                eta = (goal - total_written) / max(rate, 1)
                print(f"{split_name}: {total_written / goal:6.1%}  {rate / 1e6:.2f}M tok/s  eta {eta / 60:.0f} min")
                last_report = now
    finally:
        if not out_file.closed:
            out_file.close()

    raise SystemExit(f"dataset ran out early: only {total_written:,} tokens written")


if __name__ == "__main__":
    main()
