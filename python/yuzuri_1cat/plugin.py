"""vLLM general plugin entry point (`vllm.general_plugins`: `koyori`).

Installed via `pip install -e .` (or `pip install .`) so vLLM / 1Cat-vLLM discovers
and loads Koyori automatically in every process (API server, EngineCore, and TP
workers) without requiring `PYTHONPATH` or `sitecustomize.py`.

Set KOYORI=1 (or legacy LLM_FOLD12=1 / YUZURI_1CAT=1) to enable hooks for a launch.
Individual features (`YUZURI_1CAT_P12_LINEAR`, `YUZURI_1CAT_P12_MOE`, `YUZURI_1CAT_P12_KV`,
etc.) retain their normal opt-in / auto-detect environment controls.
"""
import os


def register() -> None:
    """Entry point invoked by `vllm.plugins.load_general_plugins()`."""
    from . import enable_from_env
    if not enable_from_env():
        return
    # 1Cat-vLLM 1.6+ SM70 preflight admission estimates raw BF16 weights before p12 folds them by ~25%.
    if (
        os.environ.get("YUZURI_1CAT_P12_LINEAR", "1") != "0"
        or os.environ.get("YUZURI_1CAT_P12_MOE", "1") != "0"
    ):
        os.environ.setdefault("VLLM_SM70_ADMISSION_MODE", "warn")
    # 1Cat-vLLM 1.6+ auto-enables FP8/GGUF-only disk PLE offload on SM70; p12_ple handles BF16 PLE in pinned RAM.
    if os.environ.get("YUZURI_1CAT_P12_PLE", "1") != "0" and (
        os.environ.get("YUZURI_1CAT_P12_LINEAR", "1") != "0"
        or os.environ.get("YUZURI_1CAT_P12_PLE") == "1"
    ):
        os.environ.setdefault("VLLM_PLE_CPU_OFFLOAD", "0")
        os.environ.setdefault("VLLM_PLE_DISK_OFFLOAD", "0")
    from yuzuri_1cat import _finder

    _finder.install()
