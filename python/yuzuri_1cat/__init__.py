"""Koyori: seam-checked runtime hook framework for vLLM / 1Cat-vLLM.

Activates when KOYORI=1 (or legacy LLM_FOLD12=1 / YUZURI_1CAT=1) and this package's python/ directory is on PYTHONPATH.
"""
__version__ = "0.3.0"


def enable_from_env():
    """Accept KOYORI (plus legacy LLM_FOLD12 / YUZURI_1CAT) prefixes and populate runtime keys."""
    import os

    flag = os.environ.get("KOYORI", os.environ.get("LLM_FOLD12", os.environ.get("YUZURI_1CAT", "0")))
    if flag != "1":
        return False
    os.environ["YUZURI_1CAT"] = "1"
    for prefix in ("LLM_FOLD12_", "KOYORI_"):
        for key, value in list(os.environ.items()):
            if key.startswith(prefix):
                os.environ["YUZURI_1CAT_" + key[len(prefix):]] = value
    return True
