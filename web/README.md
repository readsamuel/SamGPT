# Dashboard

A browser front end for the models in this workspace. It runs on the PC and starts when the PC does.
Open **http://100.97.9.97:3000** from any device on your Tailscale network.

- **Chat** (`/`): a chat app for the Qwen models with streaming replies, a collapsible "thinking" view and a reasoning level control.
  It also has saved chats with search, rename and delete, an incognito mode, and a live neural-network visualisation that reacts to each token.
- **Admin** (`/admin`): has six tabs.
  - **Overview:** live GPU, VRAM, CPU, RAM, temperature, power and network charts.
  - **Models:** load and unload models, see whether each unload was verified, change model settings, and choose which model loads at startup.
    It also has the **CPU helpers** card: turn them on or off, restart them, and set how many CPU threads they may use.
  - **Memory:** see what the models know about you and which chat each fact came from. You can add or delete facts, or clear them all.
  - **Performance:** tokens per second and time to first token for each reply.
  - **Settings:** choose the default model, set idle unload, turn conversation saving on or off, and edit the system prompt.
  - **Activity:** a log of loads, unloads and errors.

## How it fits together

```
browser ──► Next.js (ui/, port 3000, all interfaces) ──/api/*──► FastAPI (server/, 127.0.0.1:8100)
                                                                   │  one model at a time
                                                                   └─► worker subprocess (server/worker.py)
                                                                        qwen4: llama-cpp-python │ qwen: transformers
```

- **One model at a time.** Each model runs in its own worker process. Unloading means the process exits, so the GPU driver gets all of its memory back.
  The server then reads VRAM through NVML to confirm the memory was released, and records the result in the Activity log.
- **No conflicts.** A single lock lines up loads, unloads and replies. Requests that arrive mid-load wait their turn, and the chat shows "waiting".
  Before loading, the server checks free VRAM and RAM. If something else is using the GPU, such as `qwen-server` or training, it refuses rather than crash.
  The Models tab then offers "Load anyway".
- **Crash handling.** If a worker dies, the server notices, logs it, and loads the model again on the next message.
- **Idle unload** (off by default) frees the GPU after a set time with no messages.
- **CPU helpers.** A second process runs two small models on the processor. It can't see the GPU (`CUDA_VISIBLE_DEVICES=""`), so it never takes VRAM from the main model.
  - **Qwen3-Embedding 0.6B** (0.6 GB) turns text into vectors, so you can search chats by meaning and the right memories can be found (~70 ms per message).
  - **Qwen3.5 2B** (1.2 GB) writes chat titles and picks out facts worth remembering (~1–2 s per job).

  Together they use about 3 GB of RAM and start in about 5 s.
  The main model also uses the CPU, for Qwen4's experts. So the helpers' background jobs (titles, memory, search indexing) wait until a reply has finished.
  Only looking up memories happens before a reply, and it takes about 70 ms.
- **Memory.** After each reply in a saved chat, the helper lists lasting facts you stated about yourself, such as your work, equipment, preferences, people and pets.
  - A fact must share words with what you actually wrote, or it's dropped. This catches invented facts.
  - Near-duplicates of known facts are skipped.
  - Before each reply, up to 6 facts close in meaning to your message are added to the system prompt. The reply shows how many were used; hover to see them.
  - Incognito chats never use memory or add to it.
  - Deleting a chat deletes the facts learned from it.
- **Context.** Each reply sees only its own chat: the system prompt (plus the date and any relevant memories), then the chat's messages. The model's earlier thinking isn't sent back.
  - The chat header has a meter showing how full the model's context is. Hover over it for the token counts.
  - Counts come from the model's own tokenizer, reported by the worker before each reply.
  - When the next message would use over 70% of the budget, the CPU helper folds the oldest messages into a running summary, bringing the chat down to about 45%. This happens in the background, after the reply.
  - From then on the model sees the summary plus the recent messages, and the meter shows "summarised".
  - Saved chats keep their summary in the chat's file; deleting the chat deletes the summary.
  - Incognito chats keep theirs in RAM only, under a random id the browser makes up for the chat, and lose it when the server restarts.
  - If a chat still overflows (e.g. one huge pasted message), the oldest messages are left out of that reply and the meter turns red and says how many.
- **Roundtable** (`/roundtable`). Two to six personas work on one task together, all played by the loaded model in turn, so it needs no extra GPU memory.
  - Drag personas from the library onto the table, round the ring to change the order, or back to the library to remove them. Click one to edit it, or make your own with **+**. Editing a preset saves your own copy.
  - The persona at the top speaks first and writes the final answer. Each turn ends with a line like `→ @Critic: check the costs`, and the server gives the next turn to that persona.
    If nobody is named, the next persona who hasn't spoken goes. On the last allowed turn the top persona writes `FINAL:` and the answer.
  - While it runs you can add a message, which the table sees after the current turn, or stop it. Closing the page stops it too.
  - The animation shows each persona as its own small network round a shared task core. The speaker fires with every token, and handoffs fly between personas as glowing packets.
  - Each turn is a normal reply, so a chat sent at the same time waits its turn. Turns are short (up to 700 tokens; 1,800 for the final answer, more with reasoning on).
- **Agent** (`/agent`). The model works on a task step by step, calling tools: run Python, run a shell command, list, read and write files.
  - Every tool runs in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox (`server/sandbox.py`), enforced by the Linux kernel rather than by the prompt.
    Inside it there is only the system (`/usr`) and the project's Python venv, both read-only, plus `/work` and `/scratch`.
    There is no network (it can't reach the internet or the dashboard itself), no home folder, no `/mnt` Windows drives, and no other processes.
    A seccomp filter refuses VM sockets (how WSL talks to Windows) and io_uring. Each run is limited to 60 s, 4 GB of memory and 64 MB per file.
  - **Abliterated models are always read-only.** `/work` (the agent workspace, `web/data/agent/workspace`) is mounted read-only for them, and the only writable places are `/scratch` and `/tmp`, which are in RAM (`/dev/shm`, tmpfs) and deleted when the task ends.
    So nothing on disk can change. The server picks this from the registry (`uncensored`), and nothing in the request, the prompt or the model's output can change it.
    A model gets workspace access only if its registry entry says `"uncensored": False`.
  - Other models (Qwen4 original, Qwen3.5 9B) may create and change files in `/work`, and nowhere else.
  - Running code and writing files ask for your approval first, unless you turn on Auto-approve or click "Allow all for this task". Listing and reading don't ask.
  - The side panel shows which sandbox the selected model gets, and the workspace's files, which you can open or delete.
- **Web access** (non-abliterated models only). See [Web access](#web-access). The original Qwen4 and Qwen3.5 can search the web, read pages and get the weather:
  - in chat, with the **Web** switch next to Reasoning;
  - in agent mode, as extra tools;
  - for desk robots, always on.

  Each reply shows what was looked up and lists its sources. The abliterated model never gets these tools.
- **Desk robots** (`http://100.97.9.97:8101/deskbot`). Robots on the Tailscale network can use the model as a spoken personal assistant. See [Desk robots](#desk-robots).
- **Model settings.** Settings marked ↻ (context length, experts in RAM, quantisation) need a reload. The Models tab shows when the running model's settings differ from the saved ones.

## Web access

Web access is in `server/webtools.py`. It has three tools: `web_search` (DuckDuckGo and other engines via `ddgs`), `read_webpage` (`trafilatura` extracts a page's main text) and `weather` (Open-Meteo). None of them needs an account.

**The model never connects to the internet itself.** It asks for a tool, the server runs it, and the model gets only the resulting text, at most 6,000 characters per page.

**Only non-abliterated models get web access.** That means models whose registry entry says `"uncensored": False`; an abliterated model never gets these tools. This is enforced on the server in three places, and nothing in the request or the prompt can change it:
- **Chat:** ignores `web: true` for other models. The Web switch only appears for models that can use it.
- **Agent mode:** offers the web tools only in the sandbox mode that non-abliterated models get, and runs them only in that mode.
- **Desk robots:** always use the original Qwen4.

**Public internet only.** Each fetch checks the address it actually connected to: after the name lookup, on every redirect, and without proxies. It refuses this PC, the home network, Tailscale, link-local and other non-public addresses. So a link can't reach the dashboard's own API, the desk-robot port or another device at home.

**Privacy:** searches go to outside search engines. The model is told never to put your personal details into a search, but whatever it searches for leaves the PC. Requests use a generic User-Agent.

## Desk robots

Desk robots call the model at `http://100.97.9.97:8101/deskbot`:

- **Web:** robots can ask about news, facts and the weather, because the model uses the [web tools](#web-access). A robot sees `"status": "searching"` while the model looks something up, and the JSON reply lists what it looked up in `looked_up`.
- **Model:** they always get Qwen4 35B-A3B (the original, not abliterated), whatever the dashboard is using. If another model is loaded, the robot's call loads Qwen4 first, which takes about 20 s.
- **Separate port:** port 8101 serves only the routes below, never the dashboard or its API.
- **Tailscale only:** it answers only callers with a Tailscale address (100.64.0.0/10). Everyone else gets 403, and a Hyper-V firewall rule (`SamGPT-Deskbot`) also blocks port 8101 from your home network.
- **One conversation per robot:** each robot is identified by its Tailscale IP and keeps its own conversation. The IP comes from the network connection, not from a header, so one robot can't read or write another's conversation.

**Personality.** In **Admin → Robots → Personality** you can write your own points, for example "dry humour", "calls me boss" or "loves space facts":
- **Every robot:** one box applies to all robots. It's saved in `settings.json` as `deskbot_personality`.
- **One robot:** a second box adds points for the selected robot. They're saved in that robot's file, and where they disagree with the points for every robot, these win.
- **When it applies:** changes take effect from the next question, with no restart.
- **Preview:** "See what the model gets" shows the exact instructions the model will get.
- **Clearing a conversation** keeps the robot's name and personality.
- **The built-in reply rules** (below) always stay underneath your points, so a personality can't make the robot start reading out Markdown, lists or links.

**What the model is told.** It's the assistant inside a desk robot. Its replies are spoken aloud, so they're short and in plain text, with no Markdown, lists, emoji or links. It's also told it has no internet or real timers, and that it remembers this robot's earlier conversations. Any Markdown, links or emoji that slip through are removed before the reply is saved or returned.

| Call | What it does |
|---|---|
| `POST /deskbot` `{"message": "…"}` | Ask something. Returns `{"reply", "robot", "model", "tokens", "seconds"}`. Optional fields: `"name"` (what the robot is called; it's remembered), `"reasoning"` (`off` by default), `"max_tokens"` (600 by default), and `"stream": true` (server-sent events: `content` tokens as they're written, then `reply` with the cleaned full text). |
| `GET /deskbot` | Check the connection: this robot's address, name, message count, and whether the model is loaded |
| `GET /deskbot/history?limit=50` | This robot's latest messages, and the summary of older ones |
| `DELETE /deskbot/history` | Forget this robot's conversation |

```sh
curl -X POST http://100.97.9.97:8101/deskbot -H 'content-type: application/json' \
  -d '{"message": "Good morning! What should I focus on first today?", "name": "Desky"}'
```

**Robot conversations:**
- **Order:** each robot's questions are answered one at a time, in order. Robots share the GPU, so when several ask at once they wait their turn, as dashboard chats do.
- **Long conversations:** the oldest turns are folded into a running summary by the CPU helper.
- **Where they're stored:** in `data/deskbot/`. They aren't shown in the dashboard's chat list or memory, and they don't feed the user memory.
- **Watching them live:** the dashboard's **Admin → Robots** tab shows which robots are online and what they're doing (thinking, searching or replying), with each robot's conversation as it streams in. Its connection log lists every call, including refused ones from outside Tailscale. The online status and the log are kept only in memory and reset when the server restarts.
- **Seeing the robots:** the dashboard can list them, with their address, name, message count and last call, at `GET /api/deskbot/robots`. That address is available only through the dashboard (port 3000), not on port 8101.
  The personality settings use these addresses, also only through the dashboard:

  | Call | What it does |
  |---|---|
  | `GET`/`PUT /api/deskbot/personality` `{"text": "…"}` | The points for every robot |
  | `PUT /api/deskbot/robots/{ip}/personality` `{"text": "…"}` | One robot's extra points |
  | `GET /api/deskbot/prompt?ip=…` | The exact instructions that robot's next question will be sent with |

## What is saved

Everything is saved on the PC in `web/data/`. This folder is not synced to the Mac and not committed to git.

| File | Contents |
|---|---|
| `conversations/*.json` | Your chats, including what the model wrote, and for long chats the running summary of their older part. Incognito chats are never saved. You can turn saving off completely in Settings. |
| `settings.json` | Dashboard and model settings |
| `perf.jsonl` | Speed figures per reply (token counts and timings only, no text) |
| `events.jsonl` | The Activity log |
| `memory.json`, `memory_vectors.npz` | Remembered facts and their embeddings. Manage them in the Memory tab. |
| `index/<chat>.npz` | Each saved chat's embeddings for search, including pieces of its text. Deleted with the chat. |
| `roundtables/*.json` | Finished or stopped roundtables: the task, personas, every turn and the final answer. Not saved when saving chats is off. Delete them from History. |
| `agent/runs/*.json` | Agent tasks: each step, the tool calls with their output, and the answer. Not saved when saving chats is off. Delete them from History. |
| `agent/workspace/` | Files the agent made (only non-abliterated models can write here) |
| `deskbot/<ip>.json` | Each desk robot's conversation and its running summary, named after the robot's Tailscale address. Delete one with `DELETE /deskbot/history` from that robot, or by deleting the file. |
| `personas.json` | Personas you made or customised |
| `logs/<model>.log`, `logs/helpers.log` | Each worker's library output (llama.cpp / transformers) |

## Prompt reuse (why messages carry a time stamp)

llama.cpp keeps its work on the last prompt and reply, and reuses it when the next prompt starts the same way. Qwen4 is a hybrid model: 3 of every 4 layers are recurrent. Recurrent layers can't rewind, so the work is reused **only when the new prompt is exactly the previous prompt and reply with more added at the end**. Change anything earlier, even one character, and the whole prompt is read again (about 1.5 s per 1,000 tokens).

So prompts are only ever added to:
- **The system prompt never changes between messages.** It used to contain the time and the memories picked for each message. Now those go in front of the newest message: `<context>…</context>` in chats, `(Monday 14 December 2026, 21:52)` for robots.
- **Each message is saved as it was sent.** A chat or robot message keeps the exact text the model got (`sent`), and replies keep the exact text the model wrote (`raw`, when cleaning changed it). Later prompts reuse these word for word.
- **Memories aren't repeated.** A memory already given earlier in a chat isn't added again.

Each reply's stats show `cache_prefix` (tokens reused) and `cache_held` (tokens the saved work held). If they don't match, `cache_diff` shows where the prompts first differed.

### Each robot and chat keeps its own saved state

llama.cpp holds just one saved state, so switching to another chat, or a robot asking something in between, would replace it. To prevent that, each robot and each dashboard chat (saved or incognito) gets a reserved copy in RAM:
- **After each reply,** while the model is free, the worker reads the conversation so far (as its next prompt will start) and keeps a copy of the result. This usually takes 0.1–0.3 s. It takes about 1–2 s when the next prompt can't carry on from what the model just did: after a reply that used web tools (the search results aren't sent again) or that reasoned (the thinking isn't sent again).
- **On the next message,** if something else has used the model since, that copy is put back (about 15 ms) instead of re-reading the whole conversation.

A copy is 70–100 MB for a short conversation and about 0.4 GB for a full 16k-token one. Up to 6 robots and 4 chats are kept, counted separately so chats can't push robots out, least recently used dropped first, and never more than 3 GB in all. A copy is dropped when its robot's conversation is cleared or its chat is deleted, and all of them go when the model is unloaded. When a copy is used, the reply's stats show `cache_restored` (tokens) and `restore_ms`; the worker log (`data/logs/<model>.log`) has a `prepared slot` line for each read-ahead.

A full re-read still happens:
- for the first message in a conversation after the model loads, or once its copy has been dropped;
- when a long conversation is summarised;
- when you change the reasoning level, switch Web on or off, or edit a robot's personality.

## Shutting the PC down

**Shut down** in the admin page's header turns the PC off, after asking first:
1. The server runs Windows' `shutdown.exe /s /t 20` (from WSL, as the normal user).
2. Every open dashboard page shows a 20-second countdown with **Cancel**, which runs `shutdown.exe /a`.
3. Six seconds before the end, the model and the CPU helpers are unloaded, so nothing is cut off mid-write.
4. Windows shuts down, stopping WSL and these services with it.

If you cancel after the model was unloaded, the same model (and the helpers) load again. The endpoints are `GET /api/power`, `POST /api/power/shutdown` and `POST /api/power/cancel`; the code is in `server/power.py` and `ui/components/power-control.tsx`. Turning the PC on again needs its power button.

## Startup

Two systemd **user** services run inside WSL. Linger is enabled, so they start without anyone logging in to WSL:

- `samgpt-api`: runs the FastAPI server and loads the startup model, Qwen4 by default (about 25 s from cold).
- `samgpt-ui`: runs the Next.js server.

The full boot sequence is:
1. Windows auto-login.
2. The `WSL KeepAlive (SamGPT)` task starts WSL.
3. systemd starts inside WSL.
4. Both services start.

```bash
ssh windows-pc 'systemctl --user status samgpt-api samgpt-ui'     # are they running?
ssh windows-pc 'journalctl --user -u samgpt-api -f'                # follow the server log
ssh windows-pc 'systemctl --user restart samgpt-api'               # restart (unloads the model cleanly first)
ssh windows-pc 'systemctl --user stop samgpt-api samgpt-ui'        # free the GPU for training
```

A Hyper-V firewall rule (`SamGPT-Dashboard`) allows port 3000 only from Tailscale addresses (100.64.0.0/10), so the page can't be reached from the home LAN.
The FastAPI port (8100) only listens on the PC itself.

> The dashboard and `qwen/serve_qwen.py` (`qwen-server`) both want the GPU. Stop one before using the other.
> The dashboard refuses to load a model if there isn't room.

## Developing

Code is edited on the Mac. The UI's `node_modules` and builds stay on the Mac; the PC only gets the built output.

```bash
cd web/ui && npm install          # once
npm run dev                       # UI on http://localhost:3000, with the API reached through a tunnel:
ssh -N -L 8100:127.0.0.1:8100 windows-pc

web/deploy.sh                     # build, ship to the PC (web/ui-dist), restart both services
```

`web/deploy.sh` does three things:
1. Runs `./remote push` for the Python code.
2. Rsyncs the standalone Next.js build.
3. Runs `deploy/install.sh` on the PC, which installs the unit files and restarts the services.

To add a model, add an entry to `server/registry.py` (backend, estimates, settings) and, if needed, a backend class to `server/worker.py`.
