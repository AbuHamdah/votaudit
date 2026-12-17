"""Tools for auditing balanced repeated measurements and decision stability."""
from .study import audit_study
from .decisions import decompose, pairs, compare_pairs
import numpy as np

__version__ = "1.0.0"
__all__ = ["audit", "audit_study", "decompose", "pairs", "compare_pairs"]


def audit(values, *, labels=None, decisions=None, factor_names=None, threshold=None,
          lower=True, ties="raise", **study_options):
    """Run the requested modules on aligned readers, without training a model.

    values has shape (reader, run, 2 controls). Supply either an aligned
    binary decision array or a fixed threshold for these same measurements.
    If labels are provided, compare the two control means over runs.
    The caller is responsible for checking reader identity and row order.
    """
    x = np.asarray(values, dtype=float)
    if threshold is not None and decisions is not None:
        raise ValueError("Choose a threshold or explicit decisions, not both.")
    result = {"study":audit_study(x, **study_options)}
    if labels is not None:
        result["pairs"] = pairs(x, labels, lower=lower, ties=ties)
    if threshold is not None:
        if not np.isscalar(threshold) or not np.isfinite(threshold):
            raise ValueError("Supply a finite threshold.")
        decisions = x < threshold if lower else x > threshold
    if decisions is not None:
        y = np.asarray(decisions)
        if not y.ndim or len(y)!=len(x):
            raise ValueError("One decision grid per reader is required.")
        if factor_names is None and y.shape==x.shape:
            factor_names=("run","control")
        result["decisions"] = decompose(y, factor_names)
    return result
