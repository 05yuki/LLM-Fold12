"""MetaPathFinder that runs seam-checked hooks after 1Cat-vLLM modules execute.

No installed vllm file is overwritten. Hooks register with after_import(module_name, fn),
verify their targets through _seam, and report on / tree / off / gone / idle at startup.
"""
import importlib
import importlib.abc
import os
import sys

_HOOKS = {}  # module_name or "pkg.*" -> list[(fn, hook_name)]


def _hooks_for(name: str) -> list:
    return _HOOKS.get(name, []) + _HOOKS.get(name.rpartition(".")[0] + ".*", [])


def _disabled_set() -> set:
    return {x.strip() for x in os.environ.get("YUZURI_1CAT_HOOKS_OFF", "").split(",") if x.strip()}


def _run(fn, module, hook_name: str = "") -> None:
    from yuzuri_1cat import _features, _seam

    name = hook_name or _features._short(fn)
    if name not in _features.TABLE:
        return fn(module)
    if name in _disabled_set() and _features.optional(name):
        return _features.note(name, "off", "disabled by YUZURI_1CAT_HOOKS_OFF")
    mark = _seam.begin(name)
    try:
        fn(module)
    except _seam.SeamError as e:
        if not _features.optional(name):
            raise
        _seam.undo(mark)
        _features.note(name, "off", str(e).removeprefix("yuzuri-1cat: "))
        print(f"[yuzuri-1cat] {name} stays off (optional): {e}", flush=True)
    else:
        _features.note(name, "tree" if _seam.carried_since(mark) == "all" else "on")
    finally:
        _seam.end(mark)


def after_import(name: str, fn, hook_name: str = "") -> None:
    """Run fn(module) after module `name` finishes executing (immediately if already imported).

    `name` may be an exact module name or `"pkg.*"` for direct children of `pkg`.
    """
    from yuzuri_1cat import _features

    resolved = hook_name or _features._short(fn)
    _HOOKS.setdefault(name, []).append((fn, resolved))
    _features.waits(fn, name, hook_name=resolved)
    if name.endswith(".*"):
        for n, m in list(sys.modules.items()):
            if n.rpartition(".")[0] + ".*" == name and getattr(m, "__spec__", None) is not None:
                _run(fn, m, resolved)
    elif name in sys.modules and getattr(sys.modules[name], "__spec__", None) is not None:
        _run(fn, sys.modules[name], resolved)


class _HookLoader(importlib.abc.Loader):
    """Run the module's real loader, then any hooks registered for it."""

    def __init__(self, inner, name: str):
        self.inner = inner
        self.name = name

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        for fn, hook_name in _hooks_for(self.name):
            _run(fn, module, hook_name)

    def __getattr__(self, attr):
        return getattr(self.inner, attr)


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._in_flight = set()

    def _others(self, fullname: str, path=None):
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(fullname, path)
            if spec is not None:
                return spec
        return None

    def find_spec(self, fullname, path=None, target=None):
        if sys.meta_path and sys.meta_path[0] is not self and self in sys.meta_path:
            # Stay first even if another sitecustomize inserts a finder after us.
            sys.meta_path.remove(self)
            sys.meta_path.insert(0, self)
        if fullname in self._in_flight or not _hooks_for(fullname):
            return None
        self._in_flight.add(fullname)
        try:
            spec = self._others(fullname, path)
        finally:
            self._in_flight.discard(fullname)
        if spec is not None and spec.loader is not None:
            spec.loader = _HookLoader(spec.loader, fullname)
        return spec


FINDER = None


def _load_extra_hooks() -> None:
    """Import any comma-separated external hook modules listed in YUZURI_1CAT_EXTRA_HOOKS."""
    raw = os.environ.get("YUZURI_1CAT_EXTRA_HOOKS", "")
    for mod_name in (x.strip() for x in raw.split(",") if x.strip()):
        try:
            importlib.import_module(mod_name)
        except Exception as e:  # noqa: BLE001
            print(f"[yuzuri-1cat] extra hook module {mod_name!r} failed to load: {type(e).__name__}: {e}", flush=True)
            raise


def install() -> None:
    global FINDER
    if FINDER is not None:
        return
    FINDER = Finder()
    sys.meta_path.insert(0, FINDER)
    from yuzuri_1cat import hooks  # noqa: F401

    _load_extra_hooks()


def reset() -> None:
    """Remove the finder and clear registered hooks (for unit tests)."""
    global FINDER
    if FINDER is not None and FINDER in sys.meta_path:
        sys.meta_path.remove(FINDER)
    FINDER = None
    _HOOKS.clear()
