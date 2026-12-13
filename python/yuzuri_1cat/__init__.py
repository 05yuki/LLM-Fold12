"""LLM-Fold12: seam-checked runtime hook framework for 1Cat-vLLM.

Activates when LLM_FOLD12=1 or YUZURI_1CAT=1 and this package's python/ directory is on PYTHONPATH.
"""
__version__ = "0.3.0"


def enable_from_env():
    """Accept both prefixes and populate the runtime's legacy cache keys."""
    import os

    if os.environ.get("LLM_FOLD12", os.environ.get("YUZURI_1CAT", "0")) != "1":
        return False
    os.environ["YUZURI_1CAT"] = "1"
    for key, value in list(os.environ.items()):
        if key.startswith("LLM_FOLD12_"):
            os.environ["YUZURI_1CAT_" + key[len("LLM_FOLD12_"):]] = value
    return True
