"""Memory and search, both built on the CPU helpers' embeddings.

Memory: short facts about the user ("The user has a dog called Biscuit"), picked out of
saved chats by the helper model. Before each reply, the facts closest in meaning to the
new message (if any are close enough) are added to the system prompt. Incognito chats are
never read from or learned from, and deleting a chat deletes the facts learned from it.

Search: each saved chat's messages are embedded in chunks, so chats can be found by
meaning ("the one about my graphics card") rather than exact words.

    data/memory.json           the facts (text, when, which chat they came from)
    data/memory_vectors.npz    their embeddings
    data/index/<chat>.npz      each chat's message embeddings (deleted with the chat)
"""

import hashlib
import json
import re
import time
import uuid

import numpy as np

from server import store

MEMORY = store.DATA / "memory.json"
MEMORY_VECTORS = store.DATA / "memory_vectors.npz"
INDEX = store.DATA / "index"
INDEX.mkdir(parents=True, exist_ok=True)

RELEVANT = 0.40      # a fact this similar to the message goes in the prompt (unrelated is ~0.1-0.3)
DUPLICATE = 0.88     # a new fact this similar to a known one is the same fact
SEARCH_MIN = 0.40    # weakest match search shows
CHUNK = 900          # characters per embedded piece of a message

EXTRACT_SYSTEM = (
    "You maintain a personal assistant's long-term memory. For each message, list the lasting facts the "
    "user states about themselves (who they are, their work, projects, equipment, preferences, the people "
    "and pets in their life), one per line starting with \"- The user\". Only what they clearly say about "
    "themselves: not what they ask about, not guesses, not things that only matter today. If there are none, "
    "which is usual, reply NONE.")
# Worked examples, given as earlier turns. The reply to a real message is checked against the message
# itself (see grounded), so nothing from these examples can leak into the memory.
EXTRACT_EXAMPLES = [
    ("how do I center a div in css?", "NONE"),
    ("I'm a nurse working night shifts, what's a good sleep routine?",
     "- The user is a nurse.\n- The user works night shifts."),
    ("explain quantum entanglement like I'm five", "NONE"),
    ("My son Leo turns 7 next week and he's obsessed with dinosaurs. Party ideas?",
     "- The user has a son called Leo.\n- The user's son Leo loves dinosaurs."),
    ("Is it worth upgrading to 32GB of RAM for gaming?", "NONE"),
    ("keep answers brief please, I read on my phone. what's the capital of Peru?",
     "- The user prefers brief answers."),
    ("write a haiku about autumn", "NONE"),
    ("help me write a cover letter for a marketing job", "NONE"),
    ("ugh I'm so stressed today, any quick tips?", "NONE"),
]
_STOP = set("""the user user's users that this with have from they their them about into your what when where which
would could should there these those been being just also very really some like such than then only over""".split())
_JUNK = re.compile(r"not (mentioned|provided|stated|given|specified)|unknown|no information|doesn't say|does not say"
                   # what they're asking for right now, or how they feel today, isn't a lasting fact
                   r"|\b(wants?|wanted|needs?|asking|asks|asked|requests?|requested|would like|is looking for"
                   r"|is trying to|wonders|is wondering|is feeling|feels|today|right now)\b", re.I)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 3 and w not in _STOP}


def grounded(fact: str, message: str) -> bool:
    """A fact must share real words with what the user wrote: this drops invented or echoed facts."""
    fw, mw = _words(fact), _words(message)
    return bool(fw) and len(fw & mw) >= max(1, len(fw) // 3)


TITLE_PROMPT = """Write a short title (2 to 6 words) for a chat that starts with this message. Reply with the title only, no quotes.

Message: {text}"""


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def clean_title(text: str) -> str:
    text = text.strip().splitlines()[0] if text.strip() else ""
    text = re.sub(r'^(title:\s*)', "", text, flags=re.I).strip(" \"'*#`.")
    return text[:60]


def parse_facts(reply: str, message: str) -> list[str]:
    """The helper's "- The user ..." lines that are grounded in the message."""
    out = []
    for line in reply.splitlines():
        line = " ".join(line.strip().lstrip("-*• ").split())
        if (line.lower().startswith("the user") and 8 <= len(line) <= 200 and not _JUNK.search(line)
                and grounded(line, message)):
            out.append(line if line.endswith(".") else line + ".")
    return out[:5]


class Memory:
    def __init__(self, helpers):
        self.h = helpers
        self.vectors: dict[str, np.ndarray] = {}
        if MEMORY_VECTORS.exists():
            with np.load(MEMORY_VECTORS) as z:
                self.vectors = {i: v.astype(np.float32) for i, v in zip(z["ids"], z["vecs"])}

    def facts(self) -> list[dict]:
        return json.loads(MEMORY.read_text())["facts"] if MEMORY.exists() else []

    def _save(self, facts: list[dict]) -> None:
        with store._lock:
            store._write_json(MEMORY, {"facts": facts})
            keep = {f["id"] for f in facts}
            self.vectors = {i: v for i, v in self.vectors.items() if i in keep}
            ids = list(self.vectors)
            vecs = np.stack([self.vectors[i] for i in ids]).astype(np.float16) if ids else np.zeros((0, 1))
            tmp = MEMORY_VECTORS.with_suffix(".tmp.npz")
            np.savez(tmp, ids=np.array(ids, dtype=str), vecs=vecs)
            tmp.replace(MEMORY_VECTORS)

    async def _matrix(self, facts: list[dict]) -> np.ndarray:
        missing = [f for f in facts if f["id"] not in self.vectors]
        if missing:
            for f, v in zip(missing, await self.h.embed([f["text"] for f in missing])):
                self.vectors[f["id"]] = np.asarray(v, dtype=np.float32)
            self._save(facts)
        return np.stack([self.vectors[f["id"]] for f in facts])

    async def relevant(self, text: str, limit: int = 6) -> list[dict]:
        facts = self.facts()
        if not facts or not self.h.ready:
            return []
        q = np.asarray((await self.h.embed([text[-2000:]], query=True))[0], dtype=np.float32)
        scores = await self._matrix(facts) @ q
        best = [i for i in np.argsort(-scores)[:limit] if scores[i] >= RELEVANT]
        return [{**facts[i], "score": round(float(scores[i]), 3)} for i in best]

    async def add(self, text: str, source: str | None = None, how: str = "learned") -> dict | None:
        """Store a fact unless an equivalent one is already known. Returns it, or None if a duplicate."""
        text = " ".join(text.split())
        if not text:
            return None
        facts = self.facts()
        v = np.asarray((await self.h.embed([text]))[0], dtype=np.float32)
        if facts and float((await self._matrix(facts) @ v).max()) >= DUPLICATE:
            return None
        fact = {"id": uuid.uuid4().hex[:10], "text": text, "t": round(time.time()), "source": source, "how": how}
        self.vectors[fact["id"]] = v
        self._save([*self.facts(), fact])
        return fact

    def remove(self, fact_id: str) -> bool:
        facts = self.facts()
        kept = [f for f in facts if f["id"] != fact_id]
        self._save(kept)
        return len(kept) < len(facts)

    def remove_source(self, cid: str) -> int:
        facts = self.facts()
        kept = [f for f in facts if f.get("source") != cid]
        if len(kept) < len(facts):
            self._save(kept)
        return len(facts) - len(kept)

    def clear(self) -> int:
        n = len(self.facts())
        self._save([])
        return n

    async def learn(self, cid: str, user_text: str) -> list[dict]:
        """Ask the helper for lasting facts in the user's message and keep the new ones."""
        if len(user_text.strip()) < 12:
            return []
        reply = await self.h.complete(user_text[:4000], system=EXTRACT_SYSTEM, examples=EXTRACT_EXAMPLES,
                                      max_tokens=160, temperature=0.0)
        added = [f for f in [await self.add(t, source=cid) for t in parse_facts(reply, user_text)] if f]
        if added:
            store.log_event("memory", "Remembered: " + " ".join(f["text"] for f in added), source=cid)
        return added


class ChatIndex:
    def __init__(self, helpers):
        self.h = helpers
        self.cache: dict[str, tuple[float, dict]] = {}

    def _path(self, cid: str):
        return INDEX / f"{cid}.npz"

    def _load(self, cid: str) -> dict | None:
        p = self._path(cid)
        if not p.exists():
            return None
        mtime = p.stat().st_mtime
        hit = self.cache.get(cid)
        if hit and hit[0] == mtime:
            return hit[1]
        with np.load(p) as z:
            data = {k: z[k] for k in z.files}
        data["vecs"] = data["vecs"].astype(np.float32)
        self.cache[cid] = (mtime, data)
        return data

    def remove(self, cid: str) -> None:
        self._path(cid).unlink(missing_ok=True)
        self.cache.pop(cid, None)

    def stale(self, convo: dict) -> bool:
        old = self._load(convo["id"])
        hashes = [_hash(m.get("content", "")) for m in convo.get("messages", [])]
        return old is None or list(old["hashes"]) != hashes

    async def update(self, cid: str) -> None:
        """Embed whatever changed in the chat since it was last indexed."""
        convo = store.get_conversation(cid)
        if not convo:
            return self.remove(cid)
        msgs = convo.get("messages", [])
        hashes = [_hash(m.get("content", "")) for m in msgs]
        old = self._load(cid)
        start = 0
        if old is not None:
            old_hashes = list(old["hashes"])
            while start < min(len(old_hashes), len(hashes)) and old_hashes[start] == hashes[start]:
                start += 1
            if start == len(hashes) == len(old_hashes):
                return
            keep = old["msg"] < start
            vecs, msg_idx, texts = list(old["vecs"][keep]), list(old["msg"][keep]), list(old["text"][keep])
        else:
            vecs, msg_idx, texts = [], [], []
        new_chunks = []
        for i in range(start, len(msgs)):
            content = (msgs[i].get("content") or "").strip()
            for j in range(0, len(content), CHUNK):
                new_chunks.append((i, content[j:j + CHUNK]))
        for (i, text), v in zip(new_chunks, await self.h.embed([t for _, t in new_chunks])):
            vecs.append(np.asarray(v, dtype=np.float32))
            msg_idx.append(i)
            texts.append(text)
        tmp = self._path(cid).with_suffix(".tmp.npz")
        np.savez(tmp, vecs=np.stack(vecs).astype(np.float16) if vecs else np.zeros((0, 1), np.float16),
                 msg=np.array(msg_idx, dtype=np.int32), text=np.array(texts, dtype=str),
                 role=np.array([msgs[i]["role"] for i in msg_idx], dtype=str), hashes=np.array(hashes, dtype=str))
        tmp.replace(self._path(cid))

    async def search(self, query: str, limit: int = 8) -> list[dict]:
        if not self.h.ready or not query.strip():
            return []
        q = np.asarray((await self.h.embed([query], query=True))[0], dtype=np.float32)
        convos = {c["id"]: c for c in store.list_conversations()}
        results = []
        for cid, c in convos.items():
            data = self._load(cid)
            if data is None or not len(data["vecs"]) or data["vecs"].shape[1] != q.shape[0]:
                continue
            scores = data["vecs"] @ q
            i = int(scores.argmax())
            if scores[i] >= SEARCH_MIN:
                results.append({"id": cid, "title": c["title"], "updated": c["updated"], "score": round(float(scores[i]), 3),
                                "snippet": " ".join(str(data["text"][i]).split())[:220], "message": int(data["msg"][i]),
                                "role": str(data["role"][i])})
        return sorted(results, key=lambda r: -r["score"])[:limit]


# ---- running summaries of long chats ----
SUMMARY_SYSTEM = ("You keep a running summary of a conversation between a user and an AI assistant. Older "
                  "messages are removed from the assistant's view, and your summary is all it will have of them.")
SUMMARY_PROMPT = """{previous}Messages to add to the summary:

{transcript}

Write the updated summary as short bullet points, at most {words} words. Keep what the assistant needs to carry on: what the user is trying to do, facts and preferences they gave, decisions made, key answers (names, numbers, commands, code identifiers) and anything still unresolved. Leave out greetings and filler. Reply with the summary only."""
CHUNK_CHARS = 14000      # transcript per helper call (~4k tokens; the helper's window is 8k)
MESSAGE_CHARS = 3000     # very long messages (pasted files, big code blocks) are shortened in the transcript


def chat_turns(messages: list[dict]) -> list[dict]:
    """The messages a model actually sees: user and assistant text, without empty or failed replies."""
    return [{"role": m["role"], "content": m["content"].strip()} for m in messages
            if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]


def turns_hash(turns: list[dict]) -> str:
    return _hash("\x1e".join(f"{t['role']}:{t['content']}" for t in turns))


def _transcript(turns: list[dict]) -> str:
    out = []
    for t in turns:
        text = t["content"] if len(t["content"]) <= MESSAGE_CHARS else t["content"][:MESSAGE_CHARS] + " […]"
        out.append(f"{'User' if t['role'] == 'user' else 'Assistant'}: {text}")
    return "\n\n".join(out)


def fold_point(turns: list[dict], covered: int, tokens_per_char: float, target_tokens: int) -> int:
    """How many of the oldest turns to summarise so the rest fit in target_tokens. Always ends before a
    user message (so the recent part starts with the user) and keeps the last exchange."""
    est = [len(t["content"]) * tokens_per_char + 8 for t in turns]
    n, remaining = covered, sum(est[covered:])
    while n < len(turns) - 2 and remaining > target_tokens:
        remaining -= est[n]
        n += 1
    while n < len(turns) - 1 and turns[n]["role"] != "user":
        n += 1
    return n if n > covered else covered


class Summaries:
    """Running summaries: saved chats keep theirs in the chat file; incognito ones only in RAM."""

    def __init__(self, helpers):
        self.h = helpers
        self.memory_only: dict[str, dict] = {}     # incognito session id -> summary (never written to disk)
        self.external: dict[str, tuple] = {}         # key prefix -> (get(key), set(key, summary)), e.g. "d:" robots
        self.running: set[str] = set()

    def get(self, key: str | None, turns: list[dict]) -> dict | None:
        """The stored summary for this chat, if it still matches the chat's opening messages."""
        if not key:
            return None
        ext = self.external.get(key[:2])
        if ext:
            s = ext[0](key)
        elif key.startswith("s:"):
            s = self.memory_only.get(key)
        else:
            c = store.get_conversation(key)
            s = c.get("summary") if c else None
        if s and 0 < s["covers"] < len(turns) and s["hash"] == turns_hash(turns[:s["covers"]]):
            return s
        return None

    async def update(self, key: str, turns: list[dict], upto: int, publish, estimate: int | None = None) -> None:
        """Fold turns[old covers:upto] into the summary, a chunk at a time."""
        old = self.get(key, turns)
        start, text = (old["covers"], old["text"]) if old else (0, "")
        if upto <= start:
            return
        self.running.add(key)
        publish({"type": "summary", "key": key, "status": "running"})
        try:
            i = start
            while i < upto:
                chunk, size = [], 0
                while i < upto and (not chunk or size + min(len(turns[i]["content"]), MESSAGE_CHARS) < CHUNK_CHARS):
                    chunk.append(turns[i])
                    size += min(len(turns[i]["content"]), MESSAGE_CHARS)
                    i += 1
                previous = f"Summary so far:\n{text}\n\n" if text else ""
                text = await self.h.complete(
                    SUMMARY_PROMPT.format(previous=previous, transcript=_transcript(chunk), words=350),
                    system=SUMMARY_SYSTEM, max_tokens=600, temperature=0.0)
            summary = {"text": text.strip(), "covers": upto, "hash": turns_hash(turns[:upto]), "t": round(time.time())}
            ext = self.external.get(key[:2])
            if ext:
                ext[1](key, summary)
            elif key.startswith("s:"):
                if len(self.memory_only) > 50:
                    self.memory_only.pop(next(iter(self.memory_only)))
                self.memory_only[key] = summary
            else:
                fields = {"summary": summary}
                ctx = (store.get_conversation(key) or {}).get("context")
                if ctx and estimate:  # so the meter is right when the chat is opened again
                    fields["context"] = {**ctx, "prompt_tokens": estimate, "completion_tokens": 0, "estimated": True,
                                         "summarized": upto, "dropped": 0}
                store.update_conversation(key, **fields)
            store.log_event("summary", f"Summarised the first {upto} messages of a chat", key=key if not key.startswith(("s:", "d:")) else None)
            publish({"type": "summary", "key": key, "status": "done", "covers": upto, "estimate": estimate})
        except Exception:
            publish({"type": "summary", "key": key, "status": "failed"})
            raise
        finally:
            self.running.discard(key)
