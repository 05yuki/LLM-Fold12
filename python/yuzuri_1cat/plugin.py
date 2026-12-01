"""vLLM general plugin entry point (`vllm.general_plugins`: `llm_fold12`).

Installed via `pip install -e .` (or `pip install .`) so vLLM / 1Cat-vLLM discovers
and loads LLM-Fold12 automatically in every process (API server, EngineCore, and TP
workers) without requiring `PYTHONPATH` or `sitecustomize.py`.

Set `YUZURI_1CAT=0` (or exclude `llm_fold12` via `VLLM_PLUGINS`) to disable completely.
Individual features (`YUZURI_1CAT_P12_LINEAR`, `YUZURI_1CAT_P12_MOE`, `YUZURI_1CAT_P12_KV`,
etc.) retain their normal opt-in / auto-detect environment controls.
"""
import os


def register() -> None:
    """Entry point invoked by `vllm.plugins.load_general_plugins()`."""
    if os.environ.get("YUZURI_1CAT", "").strip() == "0":
        return
    from yuzuri_1cat import _finder

    _finder.install()
