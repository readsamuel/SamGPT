# SamGPT

A small GPT language model trained from scratch on [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
The code is developed on a Mac and trained on a Windows PC with an RTX 3060 (12 GB).

The model is GPT-2 style with Llama-style upgrades (RoPE, RMSNorm, SwiGLU), and
training uses bf16 mixed precision, gradient accumulation and a cosine learning-rate schedule.

| File | What it does |
|---|---|
| `prepare.py` | Downloads FineWeb-Edu and tokenizes it into `data/train.bin` and `data/val.bin` |
| `model.py` | The GPT model |
| `train.py` | Trains a model from a config; saves checkpoints and supports resuming |
| `sample.py` | Generates text from a trained model |
| `configs/` | Model sizes: `tiny` (Mac test), `small` (~51M), `gpt2` (~124M) |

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
pip install -r requirements.txt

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
   (Stable → Windows → Pip → Python → the newest CUDA), with the same torch version as `requirements.txt`.
   Then install the rest:
   ```powershell
   pip install -r requirements.txt
   python -c "import torch; print(torch.cuda.is_available())"   # must print True
   ```
4. Check everything works, then prepare the real data and train:
   ```powershell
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
- **Outputs**, all in `out/<config>/`:
  - `best.pt`: the weights with the lowest validation loss (used by `sample.py`)
  - `ckpt.pt`: the latest full checkpoint, including the optimizer state (used by `--resume`)
  - `log.csv`: losses at each evaluation, to chart progress
- **What the loss means:** it starts around 10.8 (random guessing). Around 4 the text is mostly
  grammatical, and around 3.3 it's GPT-2-small quality.
- **Moving models between machines:** `data/` and `out/` are ignored by Git. Copy checkpoints
  across directly, or upload them to the Hugging Face Hub.

## Next steps

This trains a **base model**: it continues text rather than answering questions.
Chat fine-tuning on [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) comes next.
