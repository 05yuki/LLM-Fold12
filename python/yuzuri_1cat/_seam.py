"""wrap(), define(), check(), put(): attach to 1Cat-vLLM functions and methods
only after verifying the seam matches what the hook was written against.
"""
import functools
import inspect
import linecache
import re
import threading


class SeamError(RuntimeError):
    pass


_CARRIED = set()
_RUNS = []  # active hook stack, innermost last: [name, undo_log, seams_tried, seams_carried]
_ABSENT = object()


def begin(name: str) -> list:
    _RUNS.append([name, [], 0, 0])
    return _RUNS[-1]


def end(mark: list) -> None:
    if mark in _RUNS:
        _RUNS.remove(mark)


def undo(mark: list) -> None:
    """Revert everything the hook installed before it failed, last-in first-out."""
    for owner, attr, old in reversed(mark[1]):
        if old is _ABSENT:
            if isinstance(owner, dict):
                owner.pop(attr, None)
            else:
                delattr(owner, attr)
        elif isinstance(owner, dict):
            owner[attr] = old
        else:
            setattr(owner, attr, old)
    mark[1].clear()


def carried_since(mark: list) -> str:
    """'all' when every seam the hook tried was already in the tree, 'some', or ''."""
    return "" if not mark[3] else "all" if mark[3] == mark[2] else "some"


def put(owner, attr: str, new) -> None:
    """setattr that a failed optional hook can undo cleanly."""
    if _RUNS:
        _RUNS[-1][1].append((owner, attr, inspect.getattr_static(owner, attr, _ABSENT)))
    setattr(owner, attr, new)


_put = put


def _tried() -> None:
    if _RUNS:
        _RUNS[-1][2] += 1


def _where(owner) -> str:
    return ".".join(
        n
        for n in (
            getattr(owner, "__module__", ""),
            getattr(owner, "__qualname__", getattr(owner, "__name__", str(owner))),
        )
        if n
    )


def _carried(where: str, have: list) -> None:
    """The 1Cat-vLLM tree already carries the same mechanism: keep its own and leave the hook off."""
    if _RUNS:
        _RUNS[-1][3] += 1
        from yuzuri_1cat import _features

        _features.note(_RUNS[-1][0], "tree", f"{where} has {have}")
    if where not in _CARRIED:
        _CARRIED.add(where)
        print(
            f"[yuzuri-1cat] {where} already has {have}: this 1Cat-vLLM carries the same mechanism, "
            f"its own runs and the hook stays off",
            flush=True,
        )


def _by_name(sig, params: list, make, target):
    """Bind calls by parameter name so added/reordered upstream parameters pass through untouched."""
    held = threading.local()
    tsig = inspect.signature(target)
    bound_self = len(tsig.parameters) < len(sig.parameters)
    names = [p for p in params if not (bound_self and p == next(iter(sig.parameters)))]

    def original(*a, **k):
        mine = inspect.Signature(
            [
                inspect.Parameter(
                    n, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=tsig.parameters[n].default
                )
                for n in names
            ]
        ).bind(*a, **k)
        ba = tsig.bind_partial()
        ba.arguments.update(held.stack[-1])
        ba.arguments.update(mine.arguments)
        ordered = {n: ba.arguments[n] for n in tsig.parameters if n in ba.arguments}
        ba.arguments.clear()
        ba.arguments.update(ordered)
        return target(*ba.args, **ba.kwargs)

    hook = make(original)

    def adapter(*a, **k):
        ba = tsig.bind(*a, **k)
        rest = {n: v for n, v in ba.arguments.items() if n not in names}
        ba.apply_defaults()
        if not hasattr(held, "stack"):
            held.stack = []
        held.stack.append(rest)
        try:
            return hook(*[ba.arguments[n] for n in names])
        finally:
            held.stack.pop()

    return adapter


def _verify_callable(owner, attr: str, params: list, adds: tuple = (), needs: tuple = ()):
    """Check owner.attr exists, matches params (or supports name-binding), and satisfies adds/needs.

    Returns (raw, orig, adapt_sig, carried_bool).
    """
    where = _where(owner)
    raw = inspect.getattr_static(owner, attr, None)
    if raw is None:
        raise SeamError(f"yuzuri-1cat: {where} has no {attr}: this 1Cat-vLLM is not the one the hook was written for")
    orig = getattr(owner, attr)
    fn0 = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
    sig = inspect.signature(fn0)
    got = list(sig.parameters)
    want = list(params)
    if want and want[-1] == "...":
        want = want[:-1]
        got = got[: len(want)]
    adapt = None
    if got != want:
        kinds = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        gone = [p for p in want if p not in sig.parameters or sig.parameters[p].kind in kinds]
        if (
            gone
            or inspect.iscoroutinefunction(fn0)
            or inspect.isgeneratorfunction(fn0)
            or inspect.isasyncgenfunction(fn0)
        ):
            raise SeamError(
                f"yuzuri-1cat: {where}.{attr} takes {list(sig.parameters)}, the hook was written for {want}"
                + (f" and {gone} is gone" if gone else "")
            )
        adapt = sig
        print(
            f"[yuzuri-1cat] {where}.{attr} takes {list(sig.parameters)} where the hook was written for {want}: "
            f"the hook works with its own names, the others pass through",
            flush=True,
        )
    if adds or needs:
        try:
            src = inspect.getsource(fn0)
        except (OSError, TypeError):
            src = ""
        have = [t for t in adds if t in src]
        if have:
            _carried(f"{where}.{attr}", have)
            return raw, orig, adapt, True
        gone = [t for t in needs if t not in src]
        if gone:
            raise SeamError(
                f"yuzuri-1cat: {where}.{attr} no longer has {gone}: the hook relies on that expression "
                f"and has nothing to attach to in this 1Cat-vLLM"
            )
    return raw, orig, adapt, False


def check(owner, attr: str, params: list, adds: tuple = (), needs: tuple = ()) -> bool:
    """Verify a seam without wrapping it (zero runtime overhead).

    Returns True when the seam is ready to attach, False when the tree already carries `adds`.
    Raises SeamError if the target, parameters, or `needs` are missing.
    """
    _tried()
    _, _, _, carried = _verify_callable(owner, attr, params, adds=adds, needs=needs)
    return not carried


def wrap(owner, attr: str, params: list, make, adds: tuple = (), needs: tuple = ()) -> None:
    """owner.attr becomes make(original) after verifying signature, adds, and needs."""
    _tried()
    raw, orig, adapt, carried = _verify_callable(owner, attr, params, adds=adds, needs=needs)
    if carried:
        return
    want = list(params)
    if want and want[-1] == "...":
        want = want[:-1]
    fn0 = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw
    target = fn0 if isinstance(raw, (staticmethod, classmethod)) else orig
    if adapt is not None:
        new = _by_name(adapt, want, make, target)
    else:
        new = make(target)
    functools.update_wrapper(new, fn0)
    if isinstance(raw, staticmethod):
        new = staticmethod(new)
    elif isinstance(raw, classmethod):
        new = classmethod(new)
    put(owner, attr, new)


def _compile_into(module_globals: dict, source: str, label: str, flags: int = 0) -> dict:
    """Compile and exec source with module_globals; inspect/tracebacks resolve label via linecache."""
    name = f"<yuzuri-1cat: {label}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    ns = {}
    exec(compile(source, name, "exec", flags=flags, dont_inherit=True), module_globals, ns)
    return ns


def define(module, source: str, label: str) -> None:
    """Define helper functions on module unless module already carries those names."""
    _tried()
    have = [n for n in _compile_into(dict(vars(module)), source, label + " (names)") if hasattr(module, n)]
    if have:
        _carried(module.__name__, have)
        return
    for n, v in _compile_into(dict(vars(module)), source, label).items():
        put(module, n, v)
