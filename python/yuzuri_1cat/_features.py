"""Registry and startup report for yuzuri-1cat hooks.

Each hook registers itself with register(name, optional=..., what=..., group=...) and attaches via
_finder.after_import(module_name, fn). Statuses:
  on    hook attached cleanly
  tree  1Cat-vLLM already carries the same mechanism; its own runs
  off   optional hook could not attach (or disabled via YUZURI_1CAT_HOOKS_OFF)
  gone  needed hook's target module is absent from this 1Cat-vLLM
  idle  target module was never imported in this launch
"""
import importlib.util
import json
import os
import sys

OPT, NEED = True, False

TABLE = {}  # hook name -> (group, optional, what)
_STATE = {}  # hook name -> [status, note]
_WAITS = {}  # hook name -> list[module_name]
_REPORTED = False


def register(name: str, optional: bool = OPT, what: str = "", group: str = "core") -> None:
    """Declare a hook in the feature table."""
    TABLE[name] = (group, optional, what)


def _short(fn) -> str:
    return getattr(fn, "_yuzuri_hook_name", None) or getattr(fn, "__module__", "").rpartition(".")[2]


def optional(name: str) -> bool:
    return TABLE.get(name, ("", NEED, ""))[1]


def waits(fn, module_name: str, hook_name: str = "") -> None:
    name = hook_name or _short(fn)
    if name in TABLE:
        mods = _WAITS.setdefault(name, [])
        if module_name not in mods:
            mods.append(module_name)


def note(name: str, status: str, text: str = "") -> None:
    """Record hook state. 'off' stays 'off'; 'tree' beside 'on' merges into 'on' with a note."""
    have = _STATE.get(name)
    if have and have[0] == "off":
        return
    if have and have[0] != status and status != "off":
        prev_status = status
        status = "on"
        text = "; ".join(
            t
            for t in (
                have[1],
                text,
                "part of it is the tree's own" if "tree" in (have[0], prev_status) else "",
            )
            if t
        )
    _STATE[name] = [status, text or (have[1] if have else "")]
    if _REPORTED and name in TABLE and (not have or have[0] != status):
        group, opt, what = TABLE[name]
        print(
            f"[LLM-Fold12] {status:4} {name} [{group}; {'optional' if opt else 'needed'}] "
            f"{_STATE[name][1] or what} (after the report: its module was first imported now)",
            flush=True,
        )
        _write(rows())


def rows() -> list:
    out = []
    for name, (group, opt, what) in TABLE.items():
        status, text = _STATE.get(name, ["idle", ""])
        if status == "idle":
            gone = []
            for mod in _WAITS.get(name, []):
                if mod.endswith(".*") or mod in sys.modules:
                    continue
                try:
                    if importlib.util.find_spec(mod) is None:
                        gone.append(mod)
                except (ImportError, ValueError):
                    gone.append(mod)
            if gone:
                status = "off" if opt else "gone"
                text = f"this 1Cat-vLLM has no {', '.join(gone)}"
        out.append((name, group, "optional" if opt else "needed", status, text or what))
    return out


def _write(got: list) -> None:
    run = os.environ.get("YUZURI_1CAT_RUN_DIR")
    if not run or not os.path.isdir(run):
        return
    try:
        path = os.path.join(run, f"hooks-{os.getpid()}.json")
        with open(path, "w") as f:
            json.dump(
                {
                    "hooks_off": [x for x in os.environ.get("YUZURI_1CAT_HOOKS_OFF", "").split(",") if x],
                    "hooks": [
                        dict(hook=n, group=g, kind=k, status=st, note=t)
                        for n, g, k, st, t in got
                    ],
                },
                f,
                indent=1,
            )
    except OSError as e:
        print(f"[LLM-Fold12] hooks.json not written: {e}", flush=True)


def report(force: bool = False) -> None:
    global _REPORTED
    if _REPORTED and not force:
        return
    _REPORTED = True
    got = rows()
    on = [r for r in got if r[3] == "on"]
    tree = [r for r in got if r[3] == "tree"]
    off = [r for r in got if r[3] == "off"]
    gone = [r for r in got if r[3] == "gone"]
    idle = [r for r in got if r[3] == "idle"]
    print(
        f"[LLM-Fold12] {len(on)} hooks on, {len(tree)} the tree's own, {len(off)} off, "
        f"{len(gone)} gone, {len(idle)} idle",
        flush=True,
    )
    for name, group, kind, status, text in got:
        if status != "idle":
            print(f"[LLM-Fold12] {status:4} {name} [{group}; {kind}] {text}", flush=True)
    if gone:
        print(
            f"[LLM-Fold12] NEEDED AND WITHOUT THEIR MODULE in this 1Cat-vLLM: "
            f"{', '.join(r[0] for r in gone)}",
            flush=True,
        )
    if idle:
        print(
            f"[LLM-Fold12] idle (target module not imported by this launch): "
            f"{', '.join(r[0] for r in idle)}",
            flush=True,
        )
    if off:
        print(
            f"[LLM-Fold12] NOT RUNNING on this 1Cat-vLLM: {', '.join(r[0] for r in off)}",
            flush=True,
        )
    _write(got)


def _report_after_load(m) -> None:
    runner_cls = getattr(m, "GPUModelRunner", None)
    if runner_cls is None or not hasattr(runner_cls, "load_model"):
        return
    orig = runner_cls.load_model

    def load_model(self, *args, **kwargs):
        got = orig(self, *args, **kwargs)
        report()
        return got

    runner_cls.load_model = load_model


def arm() -> None:
    from yuzuri_1cat._finder import after_import

    after_import("vllm.v1.worker.gpu_model_runner", _report_after_load)


def reset() -> None:
    """Clear runtime state (for unit tests)."""
    global _REPORTED
    TABLE.clear()
    _STATE.clear()
    _WAITS.clear()
    _REPORTED = False


if __name__ == "__main__":
    from yuzuri_1cat import hooks  # noqa: F401

    print("| hook | group | without it | what |\n|---|---|---|---|")
    for name, (group, opt, what) in TABLE.items():
        print(f"| `{name}` | {group} | {'launch goes on, reported' if opt else 'launch stops'} | {what} |")
