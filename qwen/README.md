# Qwen3.5-9B

Run [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), an open 9B-parameter model from Alibaba (Apache-2.0),
locally on an RTX 3060 (12 GB) with Hugging Face `transformers`.

The full model is ~19 GB in bf16, so `chat_qwen.py` loads it in **4-bit** (NF4, via bitsandbytes): about 7 GB of VRAM.
It needs a CUDA GPU.

| File | What it does |
|---|---|
| `chat_qwen.py` | Chat with the model: interactive, or one question at a time |
| `requirements.txt` | Python packages for this project |

## Setup

```bash
python3 -m venv .venv          # in the workspace root; shared by both projects
source .venv/bin/activate
cd qwen
pip install -r requirements.txt
```

The first run downloads the weights (~19 GB) into the Hugging Face cache, `~/.cache/huggingface/hub`.
Set `HF_HOME` to keep them somewhere else.

## Usage

```bash
python chat_qwen.py                                # interactive: /reset, /think, /quit
python chat_qwen.py "Why is the sky blue?"         # one question, one answer
python chat_qwen.py --think "What is 17 * 23?"     # reason step by step first (shown in grey)
python chat_qwen.py --system "Answer in one sentence."
```

| Option | Default | |
|---|---|---|
| `--think` | off | Lets the model reason inside `<think>…</think>` before answering: slower, better at maths and logic |
| `--tokens` | 1024 (4096 with `--think`) | Maximum tokens per reply |
| `--temperature` | 0.7 (0.6 with `--think`) | Qwen's recommended values; lower is more predictable |
| `--bits` | 4 | 4 (~7 GB VRAM), 8 (~11 GB) or 16 (~20 GB, won't fit a 3060) |
| `--model` | `Qwen/Qwen3.5-9B` | Any compatible Hugging Face model id |
| `--seed` | random | Fix it to repeat a reply |

## Chat format

Messages are wrapped by the model's own chat template (ChatML):

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

The model writes its reply after `<|im_start|>assistant` and ends it with `<|im_end|>`. With thinking off,
the template inserts an empty `<think></think>` so it answers straight away.

## Running on the PC from the Mac

With `../remote` (see the workspace README), from inside `qwen/`:

```bash
../remote exec python chat_qwen.py                          # interactive chat on the PC
../remote exec python chat_qwen.py "Why is the sky blue?"
```
