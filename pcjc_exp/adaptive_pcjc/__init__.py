"""Architecture-adaptive strict-PTQ PCJC-v2 routing."""

from .config import (
    ADAPTIVE_PCJC_VARIANTS,
    resolve_adaptive_pcjc_config,
    resolve_adaptive_pcjc_variant,
)

__all__ = [
    "ADAPTIVE_PCJC_VARIANTS",
    "resolve_adaptive_pcjc_config",
    "resolve_adaptive_pcjc_variant",
]

