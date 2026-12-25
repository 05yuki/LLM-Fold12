"""Top-level package for Koyori (engine-agnostic BF16->p12 MOD + vLLM plugin)."""
from yuzuri_1cat import __version__, _features, _finder, _seam, plugin
from koyori.mod import FoldSummary, P12Linear, fold_model, pack_bf16, unpack_bf16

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
