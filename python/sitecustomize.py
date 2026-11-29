"""Thin sitecustomize shim for PYTHONPATH-based loading (no venv edits required).

Set PYTHONPATH=/path/to/yuzuri-1cat/python:... and YUZURI_1CAT=1.
"""
import yuzuri_1cat._boot  # noqa: F401
