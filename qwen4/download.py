"""Download Huihui-Qwen4-35B-A3B-abliterated as GGUF (for llama.cpp) into the Hugging Face cache.

Usage:
    python download.py                 # Q4_K_M, ~35 GB (the default; fits a 12 GB GPU + 26 GB RAM)
    python download.py --quant UD-IQ3_XXS

Safe to re-run: finished files are skipped and interrupted ones resume.
"""

import argparse

from huggingface_hub import snapshot_download

REPO = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF"
DEFAULT_QUANT = "UD-Q4_K_M"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quant", default=DEFAULT_QUANT, help=f"quantisation folder in the repo (default {DEFAULT_QUANT})")
    args = parser.parse_args()
    path = snapshot_download(REPO, allow_patterns=[f"unsloth/{args.quant}/*"])
    print(f"done: {path}/unsloth/{args.quant}")


if __name__ == "__main__":
    main()
