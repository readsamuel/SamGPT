"""Tools the assistant can call to look things up: web search, reading a web page, and Wikipedia.

The model asks for a tool in Qwen's format (see parse_tool_calls); the server runs it
with run_tool() and passes the result back so the model can continue its answer.

Web search uses DuckDuckGo (via the `ddgs` package, no account needed), or Brave's
official Search API if the BRAVE_API_KEY environment variable is set.
"""

import json
import os
import re
import urllib.parse
import urllib.request

USER_AGENT = "Mozilla/5.0 (compatible; personal-assistant/0.1)"
MAX_PAGE_CHARS = 6000  # what read_webpage returns, so a page can't flood the context

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "web_search",
        "description": "Search the web. Use for current events, recent facts, or anything you are unsure about. "
                       "Returns titles, URLs and short snippets.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Search terms, like you would type into a search engine"}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_webpage",
        "description": "Read the main text of a web page, e.g. a result from web_search, when the snippet "
                       "isn't enough.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string", "description": "The full URL, starting with http:// or https://"}},
            "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "wikipedia",
        "description": "Look up a topic on English Wikipedia and return the introduction of the best-matching "
                       "article. Good for established facts about people, places, science and history.",
        "parameters": {"type": "object", "properties": {
            "topic": {"type": "string", "description": "The topic or article title"}},
            "required": ["topic"]}}},
]

TOOL_GUIDANCE = (
    "You can look things up with tools. Use web_search for current events, recent information, or facts "
    "you aren't sure about; use read_webpage to read a promising result in full; use wikipedia for "
    "established facts. Don't use tools for things you already know well or for casual chat. "
    "Your own knowledge stops well before today's date (given above), so for anything 'latest', 'current' "
    "or 'recent', don't put years from memory into the search: search without a year or with the current "
    "year, and trust newer results over what you remember. If the results look out of date, search again. "
    "Never put the user's personal details (their name, where they live, etc.) into a search unless they "
    "ask you to. After using tools, answer in your own words and list the sources you used as URLs at the end. "
    "Only list sources you actually looked up with a tool in this conversation; never invent or guess a URL."
)


def _get(url: str, timeout: int = 15, limit: int = 3_000_000) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(limit), r.headers.get("Content-Type", "")


# ---- the tools ----
def web_search(query: str, max_results: int = 5) -> str:
    key = os.environ.get("BRAVE_API_KEY")
    if key:
        url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
            {"q": query, "count": max_results})
        req = urllib.request.Request(url, headers={"Accept": "application/json", "X-Subscription-Token": key})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.load(r)
        results = [{"title": x.get("title", ""), "url": x.get("url", ""),
                    "snippet": re.sub(r"<[^>]+>", "", x.get("description", ""))}
                   for x in data.get("web", {}).get("results", [])[:max_results]]
    else:
        results = _ddgs_search(query, max_results)
    if not results:
        return "No results."
    return "\n\n".join(f"[{i}] {r['title']}\n{r['url']}\n{r['snippet']}" for i, r in enumerate(results, 1))


def _ddgs_search(query: str, max_results: int) -> list[dict]:
    """Search via ddgs. Its engines are scraped, so any one can be rate-limited or return
    unusable redirect links: try them in turn and keep only results with real URLs."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # urllib3's optional-SOCKS warning
        from ddgs import DDGS
        for backend in ("auto", "bing", "yahoo", "duckduckgo", "brave"):
            try:
                hits = DDGS().text(query, max_results=max_results, backend=backend)
            except Exception:
                continue
            results = [{"title": x.get("title", ""), "url": x.get("href", ""), "snippet": x.get("body", "")}
                       for x in hits if str(x.get("href", "")).startswith(("http://", "https://"))]
            if results:
                return results
    return []


def read_webpage(url: str) -> str:
    if not re.match(r"https?://", url):
        return "Error: the URL must start with http:// or https://"
    raw, ctype = _get(url)
    if "html" not in ctype and "text" not in ctype:
        return f"Error: not a web page ({ctype or 'unknown type'})"
    import trafilatura
    text = trafilatura.extract(raw.decode("utf-8", errors="replace"), include_links=False,
                               include_tables=True, favor_precision=True) or ""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return "Error: couldn't find readable text on that page."
    if len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + "\n[… page truncated]"
    return text


def wikipedia(topic: str) -> str:
    api = "https://en.wikipedia.org/w/api.php?"
    search = json.loads(_get(api + urllib.parse.urlencode(
        {"action": "query", "list": "search", "srsearch": topic, "srlimit": 1, "format": "json"}))[0])
    hits = search.get("query", {}).get("search", [])
    if not hits:
        return f"No Wikipedia article found for {topic!r}."
    title = hits[0]["title"]
    page = json.loads(_get(api + urllib.parse.urlencode(
        {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "redirects": 1,
         "titles": title, "format": "json"}))[0])
    extract = next(iter(page["query"]["pages"].values())).get("extract", "").strip()
    url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
    return f"{title}\n{url}\n\n{extract[:MAX_PAGE_CHARS]}"


TOOLS = {"web_search": web_search, "read_webpage": read_webpage, "wikipedia": wikipedia}


def run_tool(name: str, args: dict) -> str:
    """Run a tool; failures come back as text so the model can see what went wrong and carry on."""
    fn = TOOLS.get(name)
    if fn is None:
        return f"Error: there is no tool called {name!r}."
    try:
        return fn(**args)
    except TypeError as e:
        return f"Error: wrong arguments for {name}: {e}"
    except Exception as e:  # network errors, timeouts, blocked sites...
        return f"Error: {name} failed: {type(e).__name__}: {e}"


def describe(name: str, args: dict) -> str:
    """A short human-readable line for the UI, e.g. 'searching the web: rust 2026 release'."""
    if name == "web_search":
        return f"searching the web: {args.get('query', '')}"
    if name == "read_webpage":
        return f"reading {args.get('url', '')}"
    if name == "wikipedia":
        return f"looking up on Wikipedia: {args.get('topic', '')}"
    return f"{name} {json.dumps(args)}"


# ---- parsing the model's tool calls ----
_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNC = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """Split a reply into (text before any tool call, [{"name", "arguments"}, ...]).

    Qwen3.5 writes <tool_call><function=NAME><parameter=P>value</parameter></function></tool_call>;
    older Qwen models write <tool_call>{"name": ..., "arguments": {...}}</tool_call>, also accepted.
    """
    start = text.find("<tool_call>")
    if start == -1:
        return text, []
    calls = []
    for body in _CALL.findall(text[start:]):
        func = _FUNC.search(body)
        if func:
            args = {k: v.strip() for k, v in _PARAM.findall(func.group(2))}
            calls.append({"name": func.group(1), "arguments": args})
            continue
        try:
            obj = json.loads(body.strip())
            calls.append({"name": obj["name"], "arguments": obj.get("arguments") or {}})
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
    return text[:start].rstrip(), calls
