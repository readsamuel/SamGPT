"""Chat with your personal assistant: a client for serve_qwen.py (start the server first).

It can search the web, read pages and look things up on Wikipedia when it needs to;
lookups are shown in grey as it makes them.

Usage:
    python assistant.py                    # continue the most recent conversation
    python assistant.py --new              # start a fresh one
    python assistant.py --conversation 20261209-181941   # continue a particular one (ids: /list)
    python assistant.py "What's on my mind lately?"   # one message, then exit

Commands while chatting:
    /new                 start a new conversation
    /list                recent conversations          /open <id>   switch to one
    /memory              what it remembers about you
    /remember <fact>     add a fact                    /forget <n>  remove fact number n
    /search <words>      search past conversations
    /think               toggle step-by-step reasoning (slower, better at maths and logic)
    /quit                exit (or Ctrl+D)
"""

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

GREY, GREEN, RESET = "\033[90m", "\033[32m", "\033[0m"


class Client:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def request(self, method: str, path: str, body: dict | None = None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=None)

    def get(self, path: str) -> dict:
        with self.request("GET", path) as r:
            return json.load(r)

    def chat(self, message: str, conversation_id: str | None, think: bool):
        """Yield the server's events: start, reasoning, content, tool, tool_result, done, remembered."""
        with self.request("POST", "/assistant/chat",
                          {"message": message, "conversation_id": conversation_id, "think": think}) as r:
            for line in r:
                line = line.decode().strip()
                if line.startswith("data: "):
                    yield json.loads(line[6:])


def send(client: Client, text: str, convo_id: str | None, think: bool) -> str | None:
    """Send one message and print the streamed reply. Returns the conversation id."""
    print(f"{GREEN}assistant>{RESET} ", end="", flush=True)
    reasoning, at_line_start = False, False
    for ev in client.chat(text, convo_id, think):
        if ev["type"] == "start":
            convo_id = ev["conversation_id"]
        elif ev["type"] == "reasoning":
            print(GREY + ev["text"] + RESET, end="", flush=True)
            reasoning = True
        elif ev["type"] == "content":
            if reasoning:
                print("\n")
                reasoning = False
            if at_line_start:
                ev["text"] = ev["text"].lstrip("\n")
            print(ev["text"], end="", flush=True)
            at_line_start = at_line_start and not ev["text"]
        elif ev["type"] == "tool":  # the assistant is looking something up
            if reasoning:
                reasoning = False
            print(("" if at_line_start else "\n") + f"{GREY}({ev['description']}){RESET}", flush=True)
            at_line_start = True
        elif ev["type"] == "tool_result" and ev.get("error"):
            print(f"{GREY}(that didn't work; trying something else){RESET}", flush=True)
        elif ev["type"] == "done":
            s = ev["stats"]
            used = f", {s['tool_calls']} lookups" if s.get("tool_calls") else ""
            print(f"\n{GREY}[{s.get('completion_tokens')} tokens, {s.get('tokens_per_second')} tok/s{used}]{RESET}")
        elif ev["type"] == "remembered" and ev["facts"]:
            for f in ev["facts"]:
                print(f"{GREY}(remembered #{f['id']}: {f['text']}){RESET}")
    print()
    return convo_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("message", nargs="?", help="send one message and exit")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="where serve_qwen.py is running")
    parser.add_argument("--new", action="store_true", help="start a new conversation")
    parser.add_argument("--conversation", help="continue the conversation with this id (see /list)")
    parser.add_argument("--think", action="store_true", help="reason step by step before answering")
    args = parser.parse_args()

    client = Client(args.url)
    try:
        client.get("/health")
    except (urllib.error.URLError, ConnectionError):
        sys.exit(f"can't reach the assistant at {args.url}: start it with `python serve_qwen.py`")

    recent = client.get("/assistant/conversations")["conversations"]
    convo_id = args.conversation or (None if args.new or not recent else recent[0]["id"])
    think = args.think

    if args.message:
        send(client, args.message, convo_id, think)
        return

    if convo_id:
        c = next((c for c in recent if c["id"] == convo_id), {"title": convo_id, "messages": "?"})
        print(f"{GREY}continuing \"{c['title']}\" ({c['messages']} messages). /new to start fresh.{RESET}")
    print(f"{GREY}/help for commands.{RESET}\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        cmd, _, arg = text.partition(" ")
        if cmd in ("/quit", "/exit"):
            break
        elif cmd == "/help":
            print(__doc__[__doc__.index("Commands"):])
        elif cmd == "/new":
            convo_id = None
            print("(new conversation)\n")
        elif cmd == "/list":
            for c in client.get("/assistant/conversations")["conversations"]:
                print(f"  {c['id']}  {c['updated']}  ({c['messages']} msgs)  {c['title']}")
            print()
        elif cmd == "/open" and arg:
            c = client.get(f"/assistant/conversations/{urllib.parse.quote(arg)}")
            if not c["messages"]:
                print("(no such conversation)\n")
                continue
            convo_id = c["id"]
            for m in c["messages"][-6:]:
                who = "you" if m["role"] == "user" else "assistant"
                print(f"{GREY}{who}> {m['content'][:300]}{RESET}")
            print()
        elif cmd == "/memory":
            facts = client.get("/assistant/memory")["facts"]
            print("\n".join(f"  {f['id']}. {f['text']}" for f in facts) or "  (nothing yet)")
            print()
        elif cmd == "/remember" and arg:
            with client.request("POST", "/assistant/memory", {"text": arg}) as r:
                added = json.load(r)["added"]
            print(f"(remembered #{added['id']})\n" if added else "(already known)\n")
        elif cmd == "/forget" and arg.isdigit():
            with client.request("DELETE", f"/assistant/memory/{arg}") as r:
                print("(forgotten)\n" if json.load(r)["removed"] else "(no such fact)\n")
        elif cmd == "/search" and arg:
            for h in client.get(f"/assistant/search?q={urllib.parse.quote(arg)}")["results"]:
                print(f"  [{h['conversation']}] {h['role']}: {h['snippet']}")
            print()
        elif cmd == "/think":
            think = not think
            print(f"(thinking {'on' if think else 'off'})\n")
        elif cmd.startswith("/"):
            print("(unknown command: /help lists them)\n")
        else:
            try:
                convo_id = send(client, text, convo_id, think)
            except (urllib.error.URLError, ConnectionError) as e:
                print(f"\n(connection to the assistant failed: {e})\n")


if __name__ == "__main__":
    main()
