# Workspace

Three separate model projects and a web dashboard for them, developed on a Mac and run on a Windows PC with an RTX 3060 (12 GB) under WSL.
Each has its own README and `requirements.txt`, and its commands are run from inside its folder.

| Folder | Project |
|---|---|
| [`samgpt/`](samgpt/README.md) | SamGPT: a small GPT language model trained from scratch, then chat fine-tuned |
| [`qwen/`](qwen/README.md) | Qwen3.5-9B: an open 9B model run locally in 4-bit |
| [`qwen4/`](qwen4/README.md) | Qwen4-35B-A3B, abliterated and original: a 35B mixture-of-experts model in 4-bit GGUF, split across GPU and RAM |
| [`web/`](web/README.md) | Dashboard: chat with the Qwen models in the browser, plus an admin page for loading models and watching the PC. Starts with the PC at http://100.97.9.97:3000 |

## Working from the Mac with `./remote`

`./remote` copies the code to the PC and runs jobs there in tmux, so they keep going if the Mac sleeps or
the connection drops. Run it from a project folder (as `../remote`) to work in the same folder on the PC:

```bash
cd qwen
../remote exec python chat_qwen.py              # run a command on the PC (interactive if needed)
../remote run NAME -- python script.py          # push, then start a long job in the background
../remote logs NAME                             # follow its output (Ctrl-C stops watching only)
../remote status                                # jobs and GPU usage
```

`./remote help` lists every command. `remote.conf` holds the PC's host and paths, and `.syncignore` lists what
is never copied (data, checkpoints, outputs and the virtual environment).
