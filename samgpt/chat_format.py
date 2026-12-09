"""The conversation format shared by prepare_chat.py, finetune.py and chat.py.

GPT-2's tokenizer has 50,257 tokens, but the model's vocabulary is padded to
50,304, so ids 50257-50303 are never used by pretraining. Four of them become
chat markers. A conversation is laid out as:

    <|endoftext|> [<|system|> text <|end|>] <|user|> text <|end|> <|assistant|> text <|end|> <|user|> ...

Only the assistant's text and its closing <|end|> are trained on (the mask),
so the model learns to answer questions and to stop, not to write them.
"""

import tiktoken

SYSTEM, USER, ASSISTANT, END = 50257, 50258, 50259, 50260
ROLE_TOKENS = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}
NAMES = {SYSTEM: "<|system|>", USER: "<|user|>", ASSISTANT: "<|assistant|>", END: "<|end|>"}


def get_encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("gpt2")


def render(messages: list[dict], enc: tiktoken.Encoding,
           encoded: list[list[int]] | None = None) -> tuple[list[int], list[int]]:
    """Turn [{"role", "content"}, ...] into (tokens, mask). mask[i] = 1 where token i is trained on.

    `encoded` can hold each message's content already tokenized (for batch encoding).
    """
    tokens, mask = [enc.eot_token], [0]
    for i, m in enumerate(messages):
        role = ROLE_TOKENS[m["role"]]
        text = encoded[i] if encoded is not None else enc.encode_ordinary(m["content"])
        learn = int(m["role"] == "assistant")
        tokens += [role, *text, END]
        mask += [0] + [learn] * len(text) + [learn]
    return tokens, mask


def prompt_tokens(messages: list[dict], enc: tiktoken.Encoding) -> list[int]:
    """The conversation so far, followed by <|assistant|>: the model continues with its reply."""
    tokens, _ = render(messages, enc)
    return tokens + [ASSISTANT]


def show(tokens: list[int], enc: tiktoken.Encoding) -> str:
    """Decode tokens with the markers written out, for checking the format."""
    out, run = [], []
    for t in tokens:
        if t < enc.n_vocab:
            run.append(t)
            continue
        out.append(enc.decode(run))
        run = []
        out.append(NAMES.get(t, f"<|{t}|>"))
    out.append(enc.decode(run))
    return "".join(out)
