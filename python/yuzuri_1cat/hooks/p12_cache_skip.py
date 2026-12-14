"""Skip reading safetensors weights that are already present in YUZURI_1CAT_P12_CACHE_DIR."""
import os
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]
from yuzuri_1cat import _features, _finder, _p12_cache

HOOK = "p12_cache_skip"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="loading",
    what="Skip reading safetensors weights already stored in YUZURI_1CAT_P12_CACHE_DIR",
)


def _rank_has_full_cache() -> tuple[bool, bool]:
    d = _p12_cache.cache_dir()
    if d is None or not d.is_dir():
        return False, False
    rank = torch.cuda.current_device() if (torch is not None and torch.cuda.is_available()) else 0
    # PLE cache: at least 4 valid ple_*.bin+json pairs present (exact rank match checked by p12_ple.load_weights)
    has_ple = sum(1 for p in d.glob("ple_*.bin") if _p12_cache.validate_cache_file(p)) >= 4
    # MoE cache: at least 80 valid w13+w2 pairs for this rank (40 layers * 2)
    has_moe = sum(1 for p in d.glob(f"moe_r{rank}_L*_w*.bin") if _p12_cache.validate_cache_file(p)) >= 80
    return has_ple, has_moe


def _hook_weight_utils(m) -> None:
    if _p12_cache.cache_dir() is None:
        return
    orig = getattr(m, "safetensors_weights_iterator", None)
    if orig is None or getattr(orig, "_yuzuri_p12_skip_wrapped", False):
        return

    def _wrapped(*args, **kwargs):
        has_ple, has_moe = _rank_has_full_cache()
        if not (has_ple or has_moe):
            return orig(*args, **kwargs)
        orig_skip = kwargs.get("skip_weight")
        skipped = [0]

        def _skip(name: str) -> bool:
            if orig_skip is not None and orig_skip(name):
                return True
            if has_ple and "ngram_embedding.shard_" in name and name.endswith(".weight"):
                skipped[0] += 1
                return True
            if has_moe and ".mlp.experts." in name and not name.startswith("mtp."):
                skipped[0] += 1
                return True
            return False

        kwargs["skip_weight"] = _skip
        print(
            f"[LLM-Fold12:p12_cache_skip] fast-path active (ple={has_ple}, moe={has_moe}): "
            "skipping cached safetensors reads",
            flush=True,
        )
        return orig(*args, **kwargs)

    _wrapped._yuzuri_p12_skip_wrapped = True
    m.safetensors_weights_iterator = _wrapped


_finder.after_import("vllm.model_executor.model_loader.weight_utils", _hook_weight_utils, hook_name=HOOK)
