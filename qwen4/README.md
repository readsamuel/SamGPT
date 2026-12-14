# Qwen4-35B-A3B (abliterated and original)

Run [huihui-ai/Huihui-Qwen4-35B-A3B-abliterated](https://huggingface.co/huihui-ai/Huihui-Qwen4-35B-A3B-abliterated) on an
RTX 3060 (12 GB) with [llama-cpp-python](https://github.com/abetlen/llama-cpp-python).
The same code also runs Qwen's original model ([unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF),
same quantisation, settings and speed) with `--original`.

The model is Qwen4-35B-A3B with its refusals removed ("abliteration": huihui changed layers 3–31). So it will answer
things the official Qwen models decline, and it hasn't been through safety tuning. Check what it says.

| File | What it does |
|---|---|
| `download.py` | Downloads the 4-bit GGUF (~35 GB) into the Hugging Face cache (`--original` for Qwen's own model) |
| `qwen4_paths.py` | Where each version lives on Hugging Face |
| `qwen4_model.py` | Loads the model and streams replies, splitting reasoning from the answer |
| `chat_qwen4.py` | Chat in the terminal |
| `build_llama_cpp.sh` | Builds llama-cpp-python with CUDA for the RTX 3060 |
| `requirements.txt` | Python packages for this project |

## Why GGUF and not transformers

The model needs about 112 GB in bf16. Transformers' 4-bit loading (bitsandbytes) can't shrink it enough:

- **Experts (64 GB):** most of the model. They're stored as single fused tensors, which bitsandbytes doesn't compress.
- **N-gram embedding tables (41 GB):** new in Qwen4, and transformers can't compress them at all.

huihui's GGUF compresses both: the 4-bit `UD-Q4_K_M` is 35 GB. It's split into two files:

- **First file, 23.7 GB:** the layers. Its checksum differs from Unsloth's original, because huihui changed the layers.
- **Second file, 11.5 GB:** mostly the n-gram tables. It's identical to Unsloth's.

## Memory

35 GB doesn't fit on a 12 GB GPU, but each token only uses 8 of the 256 experts in each layer (~3B parameters). So:

- **GPU:** attention, the shared experts, and the experts of the last layers.
- **RAM:** the experts of the first `--cpu-moe-layers` layers (default 26 of 40), which run on the CPU. llama-cpp-python
  doesn't expose this setting, so `qwen4_model.py` passes llama.cpp's tensor overrides itself (like `--n-cpu-moe`).
- **n-gram tables:** read from disk as needed (memory-mapped).

WSL needs about 26 GB of RAM for this, so `C:\Users\samre\.wslconfig` sets `memory=26GB` (the PC has 32 GB). With 26 layers in RAM
it uses ~10 GB of VRAM and runs at ~34 tokens/s. 24 was no faster; 30 was ~18 tokens/s.

## Setup

```bash
source ../.venv/bin/activate
python download.py                   # ~35 GB, resumes if interrupted
python download.py --original        # Qwen's original model: only ~24 GB more, since the second file is shared
```

llama-cpp-python must be built with CUDA, from its main branch: the 0.3.38 release bundles a llama.cpp from before
Qwen4 support and can't read the model's tokenizer. The script does everything, using the CUDA compiler from pip
(no system CUDA install), and resumes downloads if the connection drops:

```bash
bash build_llama_cpp.sh               # ~10 min; ends with "GPU offload: True"
```

## Chat

```bash
python chat_qwen4.py                          # interactive
python chat_qwen4.py "Why is the sky blue?"   # one question
python chat_qwen4.py --original               # Qwen's original model
python chat_qwen4.py --effort high "What's 17 × 23?"
```

`--effort` (or `/effort` while chatting) sets how much it reasons before answering: `off` (default, fastest), `low`,
`high` (Qwen's default) or `xhigh`. Reasoning is shown in grey.

Options: `--system`, `--tokens`, `--temperature` (default 1.0, Qwen's recommendation), `--seed`, `--ctx` (default
16,384 tokens), `--cpu-moe-layers`, `--quant` (another folder from the repo, e.g. `UD-IQ3_XXS`), `--verbose`.

From the Mac: `../remote run qwen4 -- python chat_qwen4.py "question"`, or `../remote shell` and run it there.
