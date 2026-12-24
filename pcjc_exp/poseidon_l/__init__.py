"""Poseidon-L-specific experiment path.

This package is intentionally separate from the existing MLP experiment code.
The top-level entry point imports it only when ``--model_backend poseidon_l`` is
selected.
"""

from .experiment import run_poseidon_l_experiment

__all__ = ["run_poseidon_l_experiment"]
