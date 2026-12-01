"""The stock unquantized MoE's in-place output on SM70 stays off when the model is compiled with Inductor.

1Cat-vLLM's modular MoE kernel writes its result into `hidden_states` on SM70 and returns that tensor
("SM70 0.0.3 unquantized MoE inplace output path"). The MoE runs behind the opaque custom op `moe_forward`,
whose output a compiler takes for a tensor of its own: Inductor reuses the input's buffer once the graph has no
further use for it, while the returned alias is still to be read. Gemma 4 26B-A4B-it on four V100s, FP16, the
default compile: a fixed reply's NLL 17.03 (PPL 2.5e7) against 2.68 with --enforce-eager and with
`"backend": "eager"`; 2.70 with the in-place output off (VLLM_SM70_DISABLE_UNQUANTIZED_MOE_INPLACE=1).

Without Inductor (--enforce-eager, or the eager backend) 1Cat's choice stands. When the launch's compile setting
cannot be read, the in-place output stays off: that costs one output tensor a call and is right either way.
"""
from yuzuri_1cat import _features, _finder, _seam

HOOK = "sm70_moe_inplace_compile"
_features.register(
    HOOK,
    optional=_features.OPT,  # a tree without this path (upstream vLLM) has nothing to keep off
    group="compat",
    what="no in-place MoE output behind the opaque moe_forward op when Inductor compiles the model",
)

_SEEN = [None]  # True: Inductor compiles this launch's model; False: it does not; None: not read yet
_TOLD = [False]


def uses_inductor(backend, mode_is_none) -> bool:
    """Whether a launch with this compile backend and mode runs Inductor's code. Unknown counts as yes."""
    if backend is None or mode_is_none is None:
        return True
    return backend == "inductor" and not mode_is_none


def _note(vllm_config) -> None:
    try:
        from vllm.config.compilation import CompilationMode

        cc = vllm_config.compilation_config
        _SEEN[0] = uses_inductor(cc.backend, cc.mode == CompilationMode.NONE)
    except Exception:  # a tree without these names: the answer stays unknown, which keeps the in-place output off
        pass


def _hook_config(m) -> None:
    """The launch's compile setting, taken where vLLM sets its current config (model construction): at forward
    time there is no current config to ask."""
    from contextlib import contextmanager

    def _make(orig):
        @contextmanager
        def set_current_vllm_config(vllm_config, check_compile=False, prefix=None):
            _note(vllm_config)
            with orig(vllm_config, check_compile=check_compile, prefix=prefix):
                yield

        return set_current_vllm_config

    _seam.wrap(m, "set_current_vllm_config", ["vllm_config", "check_compile", "prefix"], _make)


def _hook(m) -> None:
    def _make(orig):
        def _can_use_sm70_0dot3_inplace_output(self, shared_experts):
            if not orig(self, shared_experts):
                return False
            if _SEEN[0] is False:
                return True
            if not _TOLD[0]:
                _TOLD[0] = True
                why = "Inductor compiles the model" if _SEEN[0] else "the compile setting could not be read"
                print(f"[yuzuri-1cat] {HOOK}: the SM70 in-place MoE output is off ({why})", flush=True)
            return False

        return _can_use_sm70_0dot3_inplace_output

    _seam.wrap(
        m.FusedMoEKernelModularImpl,
        "_can_use_sm70_0dot3_inplace_output",
        ["self", "shared_experts"],
        _make,
    )


_finder.after_import("vllm.config.vllm", _hook_config, hook_name=HOOK)
_finder.after_import("vllm.model_executor.layers.fused_moe.modular_kernel", _hook, hook_name=HOOK)
