"""The torch.compile cache key takes this package's state.

vLLM names its compile cache directory by a hash of its own environment variables, config and traced code
(envs.compile_factors and friends). The package's hooks change what the compiled graphs do without changing any
of those: artifacts compiled by a launch without the package (or with another set of its parts) were loaded by
the next launch. Stock artifacts under p12_linear read the weights the hook had released
("The tensor has a non-zero number of elements, but its data is not allocated yet").

The key gains the YUZURI_1CAT_* variables that choose the parts (not the library paths and the run directory) and
a digest of the package's Python sources.
"""
import hashlib
import os

from yuzuri_1cat import _features, _finder, _seam

HOOK = "compile_cache_factors"
_features.register(
    HOOK,
    optional=_features.NEED,
    group="compat",
    what="the compile cache key covers the package's parts and sources",
)

_NOT_A_CHOICE = ("_LIB", "_LIB_DIR", "_RUN_DIR")
_ENV_PREFIXES = ("KOYORI", "YUZURI_1CAT", "LLM_FOLD12", "P12_", "G31_GEMM_ATTN")
_DIGEST = []


def env_factors(environ) -> dict:
    """The package/p12 environment variables that decide what the hooks do."""
    return {k: v for k, v in sorted(environ.items())
            if k.startswith(_ENV_PREFIXES) and not k.endswith(_NOT_A_CHOICE)}


def source_digest(root: str) -> str:
    h = hashlib.sha256()
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for f in sorted(files):
            if f.endswith(".py"):
                p = os.path.join(d, f)
                h.update(os.path.relpath(p, root).encode())
                with open(p, "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()


def _hook(m) -> None:
    def _make(orig):
        def compile_factors(*args, **kwargs):
            out = dict(orig(*args, **kwargs))
            if not _DIGEST:
                _DIGEST.append(source_digest(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            out["YUZURI_1CAT"] = {"env": env_factors(os.environ), "sources": _DIGEST[0]}
            return out

        return compile_factors

    _seam.wrap(m, "compile_factors", ["..."], _make)  # 1Cat takes a kernel config, upstream vLLM nothing


_finder.after_import("vllm.envs", _hook, hook_name=HOOK)
