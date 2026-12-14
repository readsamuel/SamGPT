"""The models the dashboard can run, what they need, and which of their settings can be changed.

Each model runs in its own worker process (worker.py), using the loading and generation
code of its project folder (qwen/ or qwen4/). To add a model, add an entry here and a
backend in worker.py.
"""

import copy
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

MODELS: dict[str, dict] = {
    "qwen4-35b-a3b": {
        "name": "Qwen4 35B-A3B Abliterated",
        "tagline": "Abliterated · mixture of experts",
        "weights": "abliterated",
        "identity": "You are Qwen4 35B-A3B, a large language model from the Qwen family, originally developed by "
                    "Alibaba Cloud's Qwen team. This copy is huihui-ai's abliterated version (its refusals removed), "
                    "a mixture-of-experts model with 35B parameters and 3B active per token.",
        "backend": "llamacpp",
        "project": "qwen4",
        "description": "Huihui's abliterated Qwen4-35B-A3B in 4-bit GGUF. 35B parameters, 3B active per token: "
                       "experts of the first layers live in RAM, everything else on the GPU.",
        "params": "35B MoE · 3B active",
        "quant": "GGUF UD-Q4_K_M",
        "est_vram_gb": 11.0,
        "est_ram_gb": 16.0,
        "reasoning": ["off", "low", "high", "xhigh"],
        "default_reasoning": "off",
        "uncensored": True,
        "viz": {"layers": 40, "experts": 256, "active_experts": 8},
        "config": [
            {"key": "cpu_moe_layers", "label": "Expert layers kept in RAM", "type": "int", "min": 0, "max": 40,
             "default": 26, "help": "Fewer is faster but needs more VRAM. 26 measured best on the 3060.",
             "reload": True},
            {"key": "n_ctx", "label": "Context length (tokens)", "type": "select",
             "options": [4096, 8192, 16384, 32768], "default": 16384, "reload": True},
            {"key": "temperature", "label": "Temperature", "type": "float", "min": 0, "max": 2, "step": 0.05,
             "default": 1.0},
            {"key": "max_tokens", "label": "Max reply tokens", "type": "int", "min": 64, "max": 16384,
             "default": 4096},
        ],
    },
    "qwen3.5-9b": {
        "name": "Qwen3.5 9B",
        "tagline": "Dense · transformers 4-bit",
        "identity": "You are Qwen3.5 9B, a large language model from the Qwen family, developed by Alibaba Cloud's "
                    "Qwen team.",
        "backend": "transformers",
        "project": "qwen",
        "description": "Alibaba's Qwen3.5-9B, loaded with Hugging Face transformers in 4-bit NF4. "
                       "Fully on the GPU; keeps Qwen's normal safety behaviour.",
        "params": "9B dense",
        "quant": "bitsandbytes NF4",
        "est_vram_gb": 8.5,
        "est_ram_gb": 4.0,
        "reasoning": ["off", "on"],
        "default_reasoning": "off",
        "uncensored": False,
        "viz": {"layers": 32, "experts": 0, "active_experts": 0},
        "config": [
            {"key": "bits", "label": "Quantisation", "type": "select", "options": [4, 8], "default": 4,
             "help": "8-bit is slightly better quality but needs ~11 GB of VRAM.", "reload": True},
            {"key": "max_context", "label": "Max prompt tokens", "type": "select",
             "options": [4096, 8192, 16384, 32768], "default": 16384, "reload": True},
            {"key": "temperature", "label": "Temperature", "type": "float", "min": 0, "max": 2, "step": 0.05,
             "default": 0.7},
            {"key": "max_tokens", "label": "Max reply tokens", "type": "int", "min": 64, "max": 16384,
             "default": 2048},
        ],
    },
}


# Qwen's original Qwen4 (not abliterated): the same architecture, quantisation and settings, other weights.
_original = copy.deepcopy(MODELS["qwen4-35b-a3b"])
_original.update({
    "name": "Qwen4 35B-A3B",
    "tagline": "Original · mixture of experts",
    "weights": "original",
    "identity": "You are Qwen4 35B-A3B, a large language model from the Qwen family, developed by Alibaba Cloud's "
                "Qwen team: a mixture-of-experts model with 35B parameters and 3B active per token.",
    "description": "Qwen's original Qwen4-35B-A3B in 4-bit GGUF (unsloth's UD-Q4_K_M). Same speed and memory as the "
                   "abliterated version, and keeps Qwen's normal safety behaviour, so the agent may let it change "
                   "files in its workspace.",
    "uncensored": False,
})
MODELS = {"qwen4-35b-a3b-original": _original, **MODELS}


def defaults(model_id: str) -> dict:
    return {c["key"]: c["default"] for c in MODELS[model_id]["config"]}


def clean_config(model_id: str, values: dict | None) -> dict:
    """Merge `values` over the defaults, keeping only known keys and clamping to their ranges."""
    out = defaults(model_id)
    for c in MODELS[model_id]["config"]:
        if not values or c["key"] not in values or values[c["key"]] is None:
            continue
        v = values[c["key"]]
        if c["type"] == "int":
            v = max(c["min"], min(c["max"], int(v)))
        elif c["type"] == "float":
            v = max(c["min"], min(c["max"], float(v)))
        elif c["type"] == "select" and v not in c["options"]:
            continue
        out[c["key"]] = v
    return out


def reload_keys(model_id: str) -> set[str]:
    """Settings that only take effect when the model is loaded."""
    return {c["key"] for c in MODELS[model_id]["config"] if c.get("reload")}
