# Qwen3.5-9B

Run [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), an open 9B-parameter model from Alibaba (Apache-2.0),
locally on an RTX 3060 (12 GB) with Hugging Face `transformers`.

The full model is ~19 GB in bf16, so it is loaded in **4-bit** (NF4, via bitsandbytes): about 8 GB of VRAM.
It needs a CUDA GPU.

| File | What it does |
|---|---|
| `serve_qwen.py` | Keeps the model loaded on the GPU and serves it over HTTP: an OpenAI-compatible API plus a personal-assistant API with memory |
| `assistant.py` | Chat with the assistant: remembers facts about you, saves conversations and searches the web when it needs to |
| `memory.py` | The assistant's long-term memory (facts and conversations, as JSON in `data/`) |
| `relevance.py` | Picks the remembered facts most related to each message once there are too many to include them all |
| `tools.py` | Tools the assistant can use to look things up: web search, reading a page, Wikipedia |
| `qwen_model.py` | Shared code: load the model in 4-bit, stream replies, split thinking from the answer |
| `chat_qwen.py` | Standalone chat that loads the model itself (no server, no memory) |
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

## Personal assistant

Start the server once; it loads the model (~1 min) and keeps it in GPU memory:

```bash
python serve_qwen.py            # http://127.0.0.1:8000, only reachable on this machine
```

Then chat with it as often as you like, instantly:

```bash
python assistant.py             # continues your most recent conversation
python assistant.py --new       # starts a fresh one
python assistant.py "Remind me what I said about my project"
```

| Command | |
|---|---|
| `/memory` | What it remembers about you |
| `/remember <fact>`, `/forget <n>` | Add or remove a fact yourself |
| `/new`, `/list`, `/open <id>` | Start, list and switch conversations |
| `/search <words>` | Search past conversations |
| `/think` | Toggle step-by-step reasoning |

**How memory works:** facts about you are added to the assistant's instructions on every message, with
today's date. After each reply the server asks the model whether your message contained anything worth
remembering (a name, preference, project, person…) and saves it, shown as `(remembered #n: …)`.
Conversations are saved and resumed, so nothing is lost when the server restarts. Everything is plain JSON
in `data/` (`facts.json` and `conversations/`), which you can read or edit, and which git and `./remote` ignore.

Up to 30 facts are included in full (`--max-facts`). Beyond that, a small embedding model
([bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), 33M parameters, on the CPU, ~7 ms) picks the 30 most
related to your message and the one before it. It matches by meaning, so "what should I get my dog?" finds
"The user has a dog called Biscuit." It won't make indirect connections, though: a restaurant question won't
reliably bring up a peanut allergy, so raise `--max-facts` if you'd rather it always saw more.

The model never changes: it "remembers" only what's put back into its prompt. Long conversations are trimmed
to the newest messages that fit in `--max-context` tokens (default 16,384).

**Looking things up:** the model's own knowledge stops well before today, so it can use three tools:

| Tool | What it does |
|---|---|
| `web_search` | Searches the web (DuckDuckGo's `ddgs` library, no account needed) and gets titles, URLs and snippets |
| `read_webpage` | Reads the main text of a page, e.g. a search result (first 6,000 characters) |
| `wikipedia` | The introduction of the best-matching English Wikipedia article |

The model decides when to use them: questions about recent or uncertain things trigger a lookup, shown in grey
as `(searching the web: …)`, and the answer ends with the URLs it used. Everyday chat and things it knows
well don't. It can make up to 4 rounds of lookups per message (`--max-tool-rounds`). Turn them off with
`--no-tools`. Search results are what the model reads, so check important facts against the sources.

`ddgs` scrapes public search engines and tries several in turn, but a quick burst of searches can still get
rate-limited. For more reliable search, get a [Brave Search API](https://brave.com/search/api/) key and start the
server with `BRAVE_API_KEY=... python serve_qwen.py`.

Searches go to outside services, so the assistant is told not to put your personal details (name, location…)
into them unless you ask it to.

**Other tools** can use `http://127.0.0.1:8000/v1/chat/completions`, an OpenAI-compatible endpoint
(no memory; `"stream": true` and `"chat_template_kwargs": {"enable_thinking": true}` supported).

## Standalone chat

`chat_qwen.py` loads the model itself on every start, with no server and no memory:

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
| `--bits` | 4 | 4 (~8 GB VRAM), 8 (~11 GB) or 16 (~20 GB, won't fit a 3060) |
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
../remote run qwen-server -- python serve_qwen.py           # start the server in the background (tmux)
../remote logs qwen-server                                  # watch it load (Ctrl-C stops watching only)
../remote exec python assistant.py                          # chat with the assistant
../remote stop qwen-server                                  # stop it and free the GPU
```
