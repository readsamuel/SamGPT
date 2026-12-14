"""Web access for non-abliterated models: search the web, read a page, get the weather.

The model never gets a network connection of its own. It asks for a tool, this server fetches
the result as text, and only that text goes back to the model. Every fetch checks the address it
actually connected to (after DNS and after every redirect) and refuses anything that isn't on the
public internet: this PC, the home network, Tailscale and so on. So a page link can't be used to
reach the dashboard's own API or another device at home.

Used by chat (the Web switch), the agent (as extra tools) and the desk robots. Searches go to
DuckDuckGo and friends via the `ddgs` package, and weather to Open-Meteo; neither needs an account.
"""

import asyncio
import http.client
import ipaddress
import json
import re
import socket
import time
import urllib.parse
import urllib.request
from typing import AsyncIterator

USER_AGENT = "Mozilla/5.0 (compatible; pkg-fetch/0.1)"   # generic: nothing about the user
PAGE_CHARS = 6000          # what read_webpage gives the model
MAX_BYTES = 3_000_000
TIMEOUT_S = 15
MAX_ROUNDS = 4             # tool rounds per reply in chat and deskbot


def allowed(spec: dict) -> bool:
    """Only models registered explicitly as not abliterated get the web."""
    return spec.get("uncensored") is False


# ---- fetching, public internet only ----
class Blocked(Exception):
    pass


def _check_ip(addr: str) -> None:
    ip = ipaddress.ip_address(addr.split("%")[0])
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    if not ip.is_global or ip.is_multicast:
        raise Blocked(f"{addr} isn't on the public internet")


class _SafeHTTP(http.client.HTTPConnection):
    def connect(self):
        super().connect()
        try:
            _check_ip(self.sock.getpeername()[0])
        except Blocked:
            self.sock.close()
            raise


class _SafeHTTPS(http.client.HTTPSConnection):
    def connect(self):
        super().connect()
        try:
            _check_ip(self.sock.getpeername()[0])
        except Blocked:
            self.sock.close()
            raise


class _HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_SafeHTTP, req)


class _HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_SafeHTTPS, req, context=self._context)


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith(("http://", "https://")):
            raise Blocked("redirected to something that isn't a web page")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# no proxies: a proxy would hide the real address from the check above
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _HTTPHandler, _HTTPSHandler, _Redirects)


def _precheck(url: str) -> None:
    """Fail fast on obvious local addresses; the connect-time check is the one that counts."""
    p = urllib.parse.urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise Blocked("the URL must start with http:// or https://")
    host = p.hostname.lower()
    if host in ("localhost",) or host.endswith((".local", ".lan", ".home", ".internal", ".ts.net", ".localhost")):
        raise Blocked(f"{host} is a local address")
    try:
        _check_ip(host)
    except ValueError:
        pass   # a name, not an address: checked when it connects


def fetch(url: str, accept: str = "*/*") -> tuple[bytes, str, str]:
    _precheck(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept,
                                               "Accept-Language": "en-GB,en;q=0.8"})
    with _opener.open(req, timeout=TIMEOUT_S) as r:
        return r.read(MAX_BYTES), r.headers.get("Content-Type", ""), r.geturl()


def _json(url: str):
    return json.loads(fetch(url, "application/json")[0])


# ---- the tools ----
def web_search(query: str, max_results: int = 5) -> dict:
    import warnings
    query = " ".join(str(query).split())[:300]
    if not query:
        return {"ok": False, "text": "Error: empty search."}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from ddgs import DDGS
        results = []
        for backend in ("auto", "bing", "duckduckgo", "brave", "yahoo"):
            try:
                hits = DDGS(timeout=10).text(query, max_results=max_results, backend=backend)
            except Exception:
                continue
            results = [{"title": x.get("title", ""), "url": x.get("href", ""), "snippet": x.get("body", "")}
                       for x in hits if str(x.get("href", "")).startswith(("http://", "https://"))]
            if results:
                break
    if not results:
        return {"ok": False, "text": "No results (the search engines may be rate-limiting; try different words)."}
    text = "\n\n".join(f"[{i}] {r['title']}\n{r['url']}\n{r['snippet']}" for i, r in enumerate(results, 1))
    return {"ok": True, "text": text, "summary": f"{len(results)} results",
            "sources": [{"title": r["title"], "url": r["url"]} for r in results]}


def read_webpage(url: str) -> dict:
    url = str(url).strip()
    try:
        raw, ctype, final = fetch(url, "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5")
    except Blocked as e:
        return {"ok": False, "text": f"Error: can't open that address: {e}."}
    except Exception as e:
        return {"ok": False, "text": f"Error: couldn't load the page ({type(e).__name__}: {str(e)[:200]})."}
    if "html" not in ctype and "text" not in ctype and "xml" not in ctype:
        return {"ok": False, "text": f"Error: that isn't a web page ({ctype or 'unknown type'})."}
    import trafilatura
    html = raw.decode("utf-8", errors="replace")
    text = trafilatura.extract(html, include_links=False, include_tables=True, favor_precision=True) or ""
    title = (re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I) or [None, ""])[1]
    title = re.sub(r"\s+", " ", title).strip()[:150]
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return {"ok": False, "text": "Error: couldn't find readable text on that page."}
    cut = len(text) > PAGE_CHARS
    text = text[:PAGE_CHARS] + ("\n[… page truncated]" if cut else "")
    return {"ok": True, "text": f"{title}\n{final}\n\n{text}", "summary": f"{len(text):,} characters",
            "sources": [{"title": title or final, "url": final}]}


WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
    82: "violent showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


def weather(place: str) -> dict:
    place = " ".join(str(place).split())[:100]
    if not place:
        return {"ok": False, "text": "Error: say which town or city."}
    # Open-Meteo's geocoder wants a bare place name; keep "London, UK" working by trying the first part too
    found = None
    for name in dict.fromkeys([place, place.split(",")[0].strip()]):
        g = _json("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
            {"name": name, "count": 1, "language": "en", "format": "json"}))
        if g.get("results"):
            found = g["results"][0]
            break
    if not found:
        return {"ok": False, "text": f"Error: couldn't find a place called {place!r}."}
    w = _json("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": found["latitude"], "longitude": found["longitude"], "timezone": "auto", "forecast_days": 3,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m,precipitation",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,sunrise,sunset",
        "wind_speed_unit": "mph"}))
    where = ", ".join(x for x in (found.get("name"), found.get("admin1"), found.get("country")) if x)
    c, d = w["current"], w["daily"]
    lines = [f"Weather for {where} (local time {c['time'].replace('T', ' ')}):",
             f"Now: {WEATHER_CODES.get(c['weather_code'], 'unknown')}, {c['temperature_2m']}°C "
             f"(feels like {c['apparent_temperature']}°C), humidity {c['relative_humidity_2m']}%, "
             f"wind {c['wind_speed_10m']} mph, precipitation {c['precipitation']} mm."]
    for i, day in enumerate(d["time"]):
        label = ("Today", "Tomorrow")[i] if i < 2 else day
        lines.append(f"{label}: {WEATHER_CODES.get(d['weather_code'][i], 'unknown')}, "
                     f"{d['temperature_2m_min'][i]} to {d['temperature_2m_max'][i]}°C, "
                     f"{d['precipitation_probability_max'][i]}% chance of rain, sunrise {d['sunrise'][i][-5:]}, "
                     f"sunset {d['sunset'][i][-5:]}.")
    return {"ok": True, "text": "\n".join(lines), "summary": where,
            "sources": [{"title": "Open-Meteo", "url": "https://open-meteo.com/"}]}


TOOLS = {
    "web_search": (web_search, "query", {
        "description": "Search the web. Use for current events, recent facts, prices, opening times, or anything "
                       "you aren't sure about. Returns titles, URLs and short snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search terms, as you'd type them into a search engine"}},
            "required": ["query"]}}),
    "read_webpage": (read_webpage, "url", {
        "description": "Read the main text of a public web page, e.g. a search result, when its snippet isn't enough.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "The full URL, starting with http:// or https://"}},
            "required": ["url"]}}),
    "weather": (weather, "place", {
        "description": "Current weather and a 3-day forecast for a town or city.",
        "parameters": {"type": "object", "properties": {
            "place": {"type": "string", "description": "Town or city, e.g. 'Manchester' or 'Paris, France'"}},
            "required": ["place"]}}),
}

GUIDANCE = (
    "You can look things up on the internet with tools: web_search for current or uncertain facts, read_webpage "
    "to read a result in full, weather for weather. Don't use tools for things you know well or for casual chat. "
    "Your own knowledge stops well before today's date, so for anything latest, current or recent, search "
    "rather than rely on memory, and trust newer results. Never put the user's personal details (name, address "
    "and so on) into a search unless they ask you to. If you don't know where the user is, ask before looking up "
    "local things like weather. After using tools, answer in your own words.")


def schemas(names=None) -> list[dict]:
    return [{"type": "function", "function": {"name": n, **TOOLS[n][2]}} for n in (names or TOOLS)]


def tools_block(schema_list: list[dict]) -> str:
    """Qwen's tool-calling instructions (the format its chat template uses)."""
    tools = "\n".join(json.dumps(s, ensure_ascii=False) for s in schema_list)
    return ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            f"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{tools}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
            "<args-json-object>}\n</tool_call>")


def label(name: str, args: dict) -> str:
    """How a call reads in the UI and the robot log."""
    if name == "web_search":
        return f"Searching the web for “{args.get('query', '')}”"
    if name == "read_webpage":
        return f"Reading {urllib.parse.urlsplit(str(args.get('url', ''))).netloc or args.get('url', '')}"
    if name == "weather":
        return f"Checking the weather in {args.get('place', '')}"
    return f"Using {name}"


async def run(name: str, args: dict) -> dict:
    """Run a web tool in a thread, with a time limit. Never raises."""
    tool = TOOLS.get(name)
    if not tool:
        return {"ok": False, "text": f"Error: there's no tool called {name!r}; use one of: {', '.join(TOOLS)}."}
    fn, key, _ = tool
    started = time.time()
    try:
        out = await asyncio.wait_for(asyncio.to_thread(fn, str(args.get(key, ""))), TIMEOUT_S * 3)
    except asyncio.TimeoutError:
        out = {"ok": False, "text": "Error: that took too long."}
    except Blocked as e:
        out = {"ok": False, "text": f"Error: can't open that address: {e}."}
    except Exception as e:
        out = {"ok": False, "text": f"Error: {type(e).__name__}: {str(e)[:200]}"}
    return {**out, "seconds": round(time.time() - started, 2)}


# ---- a reply that may use web tools: chat and deskbot ----
CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)
MARKERS = ("<tool_call>", "<function=", "<tool_response>")


class _Visible:
    """Streams the reply's text but holds back anything that turns out to be a tool call."""

    def __init__(self):
        self.buf, self.hidden = "", False

    def feed(self, text: str) -> str:
        if self.hidden:
            return ""
        self.buf += text
        out = ""
        while self.buf:
            i = self.buf.find("<")
            if i < 0:
                out, self.buf = out + self.buf, ""
                break
            out, rest = out + self.buf[:i], self.buf[i:]
            if any(rest.startswith(m) for m in MARKERS):
                self.hidden, self.buf = True, ""
                break
            if any(m.startswith(rest) for m in MARKERS):
                self.buf = rest          # could still become a marker: wait for more
                break
            out, self.buf = out + "<", rest[1:]
        return out

    def flush(self) -> str:
        out, self.buf = ("" if self.hidden else self.buf), ""
        return out


def parse_calls(text: str) -> list[dict]:
    from server.agent import parse_calls as _parse
    return _parse(text)


def tool_message(name: str, result: dict) -> str:
    return f"<tool_response>\n[{name}]\n{result['text']}\n</tool_response>"


async def reply_with_tools(manager, model_id: str, prompt: list[dict], reasoning: str, temperature: float | None,
                           max_tokens: int, rounds: int = MAX_ROUNDS, slot: str | None = None) -> AsyncIterator[dict]:
    """manager.generate, plus tool rounds. Yields the usual events (content is only what the user should
    see), plus tool_call / tool_result. Only the last round's done event is passed on, with the token
    counts of every round added up."""
    msgs = list(prompt)
    totals = {"completion_tokens": 0, "seconds": 0.0}
    said_something = False
    for rnd in range(rounds + 1):
        last = rnd == rounds
        if last and rnd:
            msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + "\n\nDon't call any more tools: answer now with what you have."}
        vis, raw, done, failed, cut = _Visible(), [], None, False, False
        first_visible = True
        async for ev in manager.generate(model_id, msgs, reasoning, temperature, max_tokens, slot=slot):
            t = ev["type"]
            if t == "content":
                raw.append(ev["text"])
                if not cut and "<tool_response>" in "".join(raw[-40:]):
                    cut = True          # it's imagining the tool's answer: stop it
                    await manager.stop_generation()
                shown = vis.feed(ev["text"])
                if shown:
                    if first_visible and said_something:
                        shown = "\n\n" + shown.lstrip()
                    first_visible = False
                    yield {"type": "content", "text": shown}
            elif t == "done":
                done = ev
            else:
                if t == "error":
                    failed = True
                yield ev
        rest = vis.flush()
        if rest:
            yield {"type": "content", "text": rest}
        if not first_visible or rest:
            said_something = True
        if done:
            s = done["stats"] or {}
            totals["completion_tokens"] += s.get("completion_tokens") or 0
            totals["seconds"] += s.get("seconds") or 0
        text = "".join(raw)
        if "<tool_response>" in text:
            text = text[:text.index("<tool_response>")]
        calls = [] if (last or failed or (done and done["cancelled"] and not cut)) else parse_calls(text)
        if not calls:
            if done:
                stats = {**(done["stats"] or {}), "completion_tokens": totals["completion_tokens"] or None,
                         "seconds": round(totals["seconds"], 2), "tool_rounds": rnd}
                yield {**done, "stats": stats, "cancelled": done["cancelled"] and not cut}
            return
        msgs.append({"role": "assistant", "content": text.strip()})
        responses = []
        for call in calls[:4]:
            name, args = call.get("name", ""), call.get("arguments") or {}
            yield {"type": "tool_call", "name": name, "arguments": args, "label": label(name, args)}
            result = await run(name, args)
            yield {"type": "tool_result", "name": name, "ok": result["ok"], "summary": result.get("summary"),
                   "sources": result.get("sources", []), "seconds": result.get("seconds"),
                   "error": None if result["ok"] else result["text"][:300]}
            responses.append(tool_message(name, result))
        msgs.append({"role": "user", "content": "\n".join(responses)})
