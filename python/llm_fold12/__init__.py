"""Compatibility alias forwarding ``llm_fold12`` to ``koyori``."""
from koyori import (
    FoldSummary,
    P12Linear,
    __all__,
    __version__,
    _features,
    _finder,
    _seam,
    fold_model,
    pack_bf16,
    plugin,
    register,
    unpack_bf16,
)
