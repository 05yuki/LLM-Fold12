"""Top-level package for LLM-Fold12 (engine-agnostic BF16->p12 MOD + vLLM plugin)."""
from yuzuri_1cat import __version__, _features, _finder, _seam, plugin
from llm_fold12.mod import FoldSummary, P12Linear, fold_model, pack_bf16, unpack_bf16

register = plugin.register

__all__ = [
    "FoldSummary",
    "P12Linear",
    "fold_model",
    "pack_bf16",
    "unpack_bf16",
    "register",
    "__version__",
    "_features",
    "_finder",
    "_seam",
    "plugin",
]
