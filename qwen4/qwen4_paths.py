"""Where each Qwen4-35B-A3B GGUF lives on Hugging Face (shared by download.py and qwen4_model.py)."""

ABLITERATED = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF"   # refusals removed
ORIGINAL = "unsloth/Qwen4-35B-A3B-GGUF"                            # Qwen's own model, unchanged
DEFAULT_QUANT = "UD-Q4_K_M"


def subdir(repo: str, quant: str) -> str:
    """The folder holding one quantisation: huihui nests unsloth's layout under unsloth/."""
    return f"unsloth/{quant}" if repo == ABLITERATED else quant
