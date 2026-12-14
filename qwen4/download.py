"""Download Qwen4-35B-A3B as GGUF (for llama.cpp) into the Hugging Face cache.

Usage:
    python download.py                 # huihui's abliterated version, Q4_K_M, ~35 GB (fits a 12 GB GPU + 26 GB RAM)
    python download.py --original      # Qwen's original (not abliterated) version, same quantisation, ~35 GB
    python download.py --quant UD-IQ3_XXS

Safe to re-run: finished files are skipped and interrupted ones resume.
"""

import argparse

from huggingface_hub import snapshot_download

from qwen4_paths import ABLITERATED, ORIGINAL, DEFAULT_QUANT, subdir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quant", default=DEFAULT_QUANT, help=f"quantisation folder in the repo (default {DEFAULT_QUANT})")
    parser.add_argument("--original", action="store_true", help="the original Qwen4 rather than the abliterated one")
    args = parser.parse_args()
    repo = ORIGINAL if args.original else ABLITERATED
    folder = subdir(repo, args.quant)
    path = snapshot_download(repo, allow_patterns=[f"{folder}/*"])
    print(f"done: {path}/{folder}")


if __name__ == "__main__":
    main()
