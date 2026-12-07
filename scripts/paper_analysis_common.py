"""Shared definitions for post-hoc analyses of the locked test predictions."""

from pathlib import Path

import numpy as np


ROOT = Path("outputs/final_test")
SEEDS = (42, 123, 456)
# Display name, family, locked IID policy, locked CL policy.
POLICIES = (
    ("Fixed TA-HRM", "ta_hrm", "validation_selected", "validation_calibrated"),
    ("ACT-Q", "ta_hrm_act", "best_quality", "best_quality"),
    ("ACT-E", "ta_hrm_act", "compute_efficient", "compute_efficient"),
    ("Transformer", "transformer", "validation_selected", "validation_calibrated"),
)


def f1(counts: np.ndarray) -> np.ndarray:
    """Return event micro-F1 from counts ordered as TP, FP and FN."""
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom != 0)
