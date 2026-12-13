"""Top-level alias package for LLM-Fold12 (re-exports yuzuri_1cat)."""
from yuzuri_1cat import __version__, _features, _finder, _seam, plugin

register = plugin.register

__all__ = ["register", "__version__", "_features", "_finder", "_seam", "plugin"]
