"""Long-term memory for the assistant: facts about the user, and saved conversations.

Everything is plain JSON under one folder (default qwen/data/, which git and ./remote ignore):

    data/facts.json                    [{"id": 3, "text": "The user's name is Sam.", "added": "2026-12-09 18:20"}, ...]
    data/conversations/<id>.json       {"id", "title", "created", "updated", "messages": [...]}

Facts go into the system prompt on every turn: all of them while there are few, otherwise
only the ones most related to the message (select_facts, using relevance.FactRanker). After each reply the server asks the
model whether the user said anything worth remembering (extraction_messages), and
saves what it finds. The user can also manage facts directly (/remember, /forget).
"""

import json
import os
import re
import threading
from datetime import datetime
from pathlib import Path

BASE_PROMPT = (
    "You are a helpful personal assistant running privately on the user's own computer. "
    "Be concise and friendly. Use what you know about the user when it's relevant, "
    "but don't mention your memory unless asked. If you don't know something, say so."
)

EXTRACT_INSTRUCTIONS = (
    "You maintain a memory of lasting facts about a user. Read the user's latest message and list any NEW "
    "facts about the user that will still be true and useful in future conversations: their name, where they "
    "live, work or study, preferences, hobbies, goals, ongoing projects, important people, pets, dates.\n"
    "Do not include questions, temporary requests, or anything already in the known facts.\n"
    "Write each fact as a short sentence starting with \"The user\". "
    "Reply with only a JSON array of strings, or [] if there is nothing new."
)


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _write_json(path: Path, obj) -> None:
    """Write via a temp file, so a crash mid-write can't corrupt the memory."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


class Memory:
    def __init__(self, root: str | Path = "data", ranker=None):
        self.root = Path(root)
        self.ranker = ranker  # a relevance.FactRanker, or None to fall back to the newest facts
        self.convo_dir = self.root / "conversations"
        self.convo_dir.mkdir(parents=True, exist_ok=True)
        self.facts_path = self.root / "facts.json"
        self.lock = threading.Lock()

    # ---- facts ----
    def facts(self) -> list[dict]:
        if not self.facts_path.exists():
            return []
        return json.loads(self.facts_path.read_text())

    def add_fact(self, text: str) -> dict | None:
        """Save a fact unless it's empty or (near-)identical to one already saved."""
        text = " ".join(text.split())
        if not text:
            return None
        with self.lock:
            facts = self.facts()
            key = _norm(text)
            if any(_norm(f["text"]) == key for f in facts):
                return None
            fact = {"id": max((f["id"] for f in facts), default=0) + 1, "text": text, "added": _now()}
            _write_json(self.facts_path, facts + [fact])
            return fact

    def remove_fact(self, fact_id: int) -> bool:
        with self.lock:
            facts = self.facts()
            kept = [f for f in facts if f["id"] != fact_id]
            if len(kept) == len(facts):
                return False
            _write_json(self.facts_path, kept)
            return True

    def select_facts(self, query: str, limit: int = 30) -> list[dict]:
        """Up to `limit` facts for the prompt: all of them if they fit, else the most relevant to `query`."""
        facts = self.facts()
        if limit <= 0 or len(facts) <= limit:
            return facts
        if self.ranker is not None and query.strip():
            return self.ranker.rank(query, facts, limit)
        return facts[-limit:]

    def system_prompt(self, base: str = BASE_PROMPT, facts: list[dict] | None = None) -> str:
        """The assistant's instructions: base prompt, today's date and time, and what it remembers
        (the given facts, or all of them)."""
        lines = [base, "", f"Current date and time: {datetime.now().strftime('%A %d %B %Y, %H:%M')}."]
        facts = self.facts() if facts is None else facts
        if facts:
            lines += ["", "What you know about the user:"] + [f"- {f['text']}" for f in facts]
        return "\n".join(lines)

    # ---- fact extraction (run by the server with the model) ----
    def extraction_messages(self, user_text: str, limit: int = 30) -> list[dict]:
        # Show the model the known facts closest to the message, so it can skip ones it already has.
        known = "\n".join(f"- {f['text']}" for f in self.select_facts(user_text, limit)) or "(none yet)"
        return [{"role": "system", "content": EXTRACT_INSTRUCTIONS},
                {"role": "user", "content": f"Known facts:\n{known}\n\nUser's latest message:\n{user_text}"}]

    @staticmethod
    def parse_facts(reply: str) -> list[str]:
        """Pull the JSON array out of the model's reply; anything unparseable counts as nothing."""
        match = re.search(r"\[.*\]", reply, re.S)
        if not match:
            return []
        try:
            items = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
        return [s.strip() for s in items if isinstance(s, str) and 3 < len(s.strip()) < 300]

    # ---- conversations ----
    def new_conversation(self) -> str:
        return datetime.now().strftime("%Y%m%d-%H%M%S")

    def load_conversation(self, convo_id: str) -> dict:
        path = self.convo_dir / f"{Path(convo_id).name}.json"
        if path.exists():
            return json.loads(path.read_text())
        return {"id": convo_id, "title": "", "created": _now(), "updated": _now(), "messages": []}

    def save_conversation(self, convo: dict) -> None:
        convo["updated"] = _now()
        if not convo.get("title"):
            first = next((m["content"] for m in convo["messages"] if m["role"] == "user"), "")
            convo["title"] = (first[:60] + "…") if len(first) > 60 else first
        with self.lock:
            _write_json(self.convo_dir / f"{Path(convo['id']).name}.json", convo)

    def list_conversations(self, limit: int = 20) -> list[dict]:
        items = []
        for path in sorted(self.convo_dir.glob("*.json"), reverse=True)[:limit]:
            c = json.loads(path.read_text())
            items.append({"id": c["id"], "title": c.get("title", ""), "updated": c.get("updated", ""),
                          "messages": len(c.get("messages", []))})
        return items

    def search_conversations(self, query: str, limit: int = 5) -> list[dict]:
        """Simple keyword search over past messages: best-matching snippets first."""
        words = {w for w in _norm(query).split() if len(w) > 2}
        if not words:
            return []
        hits = []
        for path in self.convo_dir.glob("*.json"):
            c = json.loads(path.read_text())
            for m in c.get("messages", []):
                text = _norm(m["content"])
                score = sum(text.count(w) for w in words)
                if score:
                    hits.append({"score": score, "conversation": c["id"], "title": c.get("title", ""),
                                 "role": m["role"], "snippet": m["content"][:200]})
        return sorted(hits, key=lambda h: -h["score"])[:limit]
