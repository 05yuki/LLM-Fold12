"""Shared library discovery for compiled CUDA kernels across env vars, wheel _libs/, and repo csrc/."""
import os


def find_lib(filename: str, env_vars: tuple[str, ...] = ()) -> str | None:
    """Return the first existing path for `filename`.

    Search order:
      1. Explicit environment variable overrides (`env_vars`).
      2. Wheel-bundled directory `yuzuri_1cat/_libs/<filename>`.
      3. Editable/source checkout directory `<repo>/csrc/<filename>`.
    """
    for var in env_vars:
        env_path = os.environ.get(var, "").strip()
        if env_path and os.path.exists(env_path):
            return env_path
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = (
        os.path.join(pkg_dir, "_libs", filename),
        os.path.abspath(os.path.join(pkg_dir, "..", "..", "csrc", filename)),
    )
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return None
