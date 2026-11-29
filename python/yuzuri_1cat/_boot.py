"""Activated by sitecustomize.py or yuzuri_1cat.pth in every Python process (including TP workers).

Nothing happens unless YUZURI_1CAT=1.
"""
import os

if os.environ.get("YUZURI_1CAT", "0") == "1":
    from yuzuri_1cat import _finder

    _finder.install()
