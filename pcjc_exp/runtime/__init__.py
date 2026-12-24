"""Result-preserving runtime helpers shared by PCJC implementations."""

from .equivalence import RuntimeMode
from .timings import StageTimings

__all__ = ["RuntimeMode", "StageTimings"]
