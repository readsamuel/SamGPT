# SamGPT

A small GPT language model trained from scratch on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
The code is developed on a Mac and trained on a Windows PC with an RTX 3060 (12 GB).

The model is GPT-2 style with Llama-style upgrades (RoPE, RMSNorm, SwiGLU), and
training uses bf16 mixed precision, gradient accumulation and a cosine learning-rate schedule.

The repo has two parts, each run from inside its own folder:

```
samgpt/   the model trained from scratch (and, on the training PC, its data/ and out/)
qwen/     Qwen3.5-9B, an open 9B model, for comparison
remote    develop on the Mac, run on the PC: ./remote run, ./remote logs, ./remote status
```

### `samgpt/`

| File | What it does |
|---|---|
| `prepare.py` | Downloads FineWeb-Edu and tokenizes it into `data/train.bin` and `data/val.bin` |
| `model.py` | The GPT model |
| `train.py` | Trains a model from a config; saves checkpoints and supports resuming |
| `sample.py` | Generates text from a trained model |
| `prepare_chat.py` | Downloads smol-smoltalk conversations and tokenizes them into `data/chat/` |
| `finetune.py` | Chat fine-tunes a trained model, training only on the assistant's replies |
| `chat.py` | Talk to a chat fine-tuned model, interactively or one question at a time |
| `chat_format.py` | The conversation format (special `<\|user\|>`, `<\|assistant\|>`, `<\|end\|>` tokens) |
| `configs/` | Model sizes: `tiny` (Mac test), `small` (~51M), `gpt2` (~124M); `small_chat` for fine-tuning |

### `qwen/`

| File | What it does |
|---|---|
| `chat_qwen.py` | Chat with Qwen3.5-9B in 4-bit on the 3060, to compare with SamGPT |

`requirements.txt` at the top installs both; each folder also has its own.
All commands below are run from inside `samgpt/` (or `qwen/`), so paths like `out/small` and `data/` live there.

## Configs

| Config | Parameters | Data to prepare | Time on an RTX 3060 |
|---|---|---|---|
| `configs/tiny.py` | 7M | `--tokens 5_000_000` | a few minutes (also runs on a Mac) |
| `configs/small.py` | 51M | `--tokens 1_000_000_000` | roughly overnight |
| `configs/gpt2.py` | 124M | `--tokens 2_600_000_000` | roughly 2–3 days |

Times are estimates: `train.py` prints the real ETA once it starts.

## Setup on the Mac (development)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r samgpt/requirements.txt

cd samgpt
python prepare.py --tokens 5_000_000
python train.py configs/tiny.py
python sample.py out/tiny "The history of science"
```

## Setup on the Windows PC (training)

1. Install [Python 3.13](https://www.python.org/downloads/) and [Git](https://git-scm.com/download/win), and
   update your NVIDIA driver.
2. Clone the repo and make a virtual environment (in PowerShell):
   ```powershell
   git clone https://github.com/readsamuel/SamGPT.git
   cd SamGPT
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the **CUDA** build of PyTorch first. A plain `pip install torch` on Windows gives a CPU-only
   version. Get the command from [pytorch.org](https://pytorch.org/get-started/locally/)
   (Stable → Windows → Pip → Python → the newest CUDA), with the same torch version as `samgpt/requirements.txt`.
   Then install the rest:
   ```powershell
   pip install -r samgpt/requirements.txt
   python -c "import torch; print(torch.cuda.is_available())"   # must print True
   ```
4. Check everything works, then prepare the real data and train:
   ```powershell
   cd samgpt
   python prepare.py --tokens 5_000_000
   python train.py configs/tiny.py

   python prepare.py --tokens 1_000_000_000     # ~2 GB on disk
   python train.py configs/small.py
   ```

### Faster training with WSL2 (optional)

`torch.compile` speeds training up noticeably, but it needs Linux, so `train.py` turns it off on Windows.
To use it, install [WSL2](https://learn.microsoft.com/windows/wsl/install) with Ubuntu, then follow the
Mac steps inside WSL with the Linux CUDA build of PyTorch. The NVIDIA Windows driver already supports CUDA in WSL2.

## Training tips

- **Stop and resume:** press Ctrl+C to save a checkpoint, then
  `python train.py configs/small.py --resume` continues from it.
- **Out of GPU memory:** halve `batch_size` and double `grad_accum` in the config. The tokens per step stay the same.
- **Outputs**, all in `samgpt/out/<config>/`:
  - `best.pt`: the weights with the lowest validation loss (used by `sample.py`)
  - `ckpt.pt`: the latest full checkpoint, including the optimizer state (used by `--resume`)
  - `log.csv`: losses at each evaluation, to chart progress
- **What the loss means:** it starts around 10.8 (random guessing). Around 4 the text is mostly
  grammatical, and around 3.3 it's GPT-2-small quality.
- **Moving models between machines:** `data/` and `out/` are ignored by Git. Copy checkpoints
  across directly, or upload them to the Hugging Face Hub.

## Chat fine-tuning

`train.py` makes a **base model**: it continues text rather than answering questions.
Fine-tuning on conversations from [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
teaches it to reply as an assistant and to stop when it's done.

```bash
python prepare_chat.py                        # ~1 GB download; ~415M tokens in data/chat/
python finetune.py configs/small_chat.py      # one epoch from out/small/best.pt, ~2 h on an RTX 3060
python chat.py out/small-chat                 # talk to it (/reset, /quit)
python chat.py out/small-chat "What causes the seasons?"
```

- **Format:** each message is wrapped in special tokens, e.g.
  `<|user|>Hi<|end|><|assistant|>Hello!<|end|>`. They use spare ids (50257-50260) in the padded
  vocabulary, so the model's shape doesn't change.
- **Only replies are trained on:** user and system text is masked out of the loss, so the model learns
  to answer, not to ask. Chat losses are therefore lower than pretraining losses and not comparable with them.
- **Lower learning rate** (2e-4 against 1e-3) so fine-tuning doesn't wipe out what pretraining learned.
- **Quality:** fine-tuning changes how the model behaves, not what it knows. A 51M model will answer
  in the right shape but often get facts wrong; fine-tune `configs/gpt2.py` for better answers
  (copy `small_chat.py` and point `init_from` at `out/gpt2/best.pt`).

## Comparing with an open model: Qwen3.5-9B

`qwen/chat_qwen.py` runs [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) (Apache-2.0) with Hugging Face
`transformers`. The full model is ~19 GB, so it's loaded in 4-bit (NF4, via bitsandbytes) and needs ~7 GB of VRAM.
It needs a CUDA GPU, so run it on the PC.

```bash
pip install -r qwen/requirements.txt               # transformers, accelerate, bitsandbytes
cd qwen
python chat_qwen.py                                # interactive; the first run downloads ~19 GB
python chat_qwen.py "Why is the sky blue?"
python chat_qwen.py --think "What is 17 * 23?"     # reasons first (shown in grey): slower, better at maths
```

Its chat format is the same idea as `samgpt/chat_format.py`, with its own markers
(`<|im_start|>user ... <|im_end|>`), applied by the model's chat template.

## Working from the Mac with `./remote`

`./remote` copies the code to the PC and runs jobs there in tmux, so they survive the Mac sleeping or the
connection dropping. Run it from a subfolder to work in the same folder on the PC:

```bash
cd samgpt
../remote run chat -- python finetune.py configs/small_chat.py   # push, then start a job
../remote logs chat                                              # follow it (Ctrl-C stops watching only)
../remote exec python chat.py out/small-chat                     # interactive chat on the PC

cd ../qwen
../remote exec python chat_qwen.py "Why is the sky blue?"
```

`./remote help` lists every command; `remote.conf` holds the host and paths.
