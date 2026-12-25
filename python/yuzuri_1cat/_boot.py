"""Activated by sitecustomize.py or yuzuri_1cat.pth in every Python process (including TP workers).

Nothing happens unless KOYORI=1 (or legacy LLM_FOLD12=1 / YUZURI_1CAT=1).
"""

from . import enable_from_env

if enable_from_env():
    from yuzuri_1cat import _finder

    _finder.install()
