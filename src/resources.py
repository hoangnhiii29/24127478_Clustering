"""Memory preflight shared by the core model and experiment ablations."""

import numpy as np
import psutil

from .utils import validate_integer


class ResourceUnavailable(RuntimeError):
    """An exact configuration exceeds the documented memory allowance."""


def check_affinity_memory(q, max_memory_gb=2.0):
    """Preflight six float64 q² arrays for affinity and spectral workspace.

    Parameters
    ----------
    q : int
        Number of vertices in the dense affinity graph.
    max_memory_gb : float, default=2.0
        Positive, finite configured budget in GiB. The effective budget is at
        most 60 percent of currently available physical memory.

    Returns
    -------
    int
        Estimated bytes for six dense float64 matrices. This conservative
        estimate is an implementation decision, not a measured peak.

    Raises
    ------
    ValueError
        For an invalid vertex count or memory budget.
    ResourceUnavailable
        If the estimated workspace exceeds the effective budget. Data and the
        requested algorithm are never reduced or approximated automatically.
    """
    q = validate_integer(q, "q")
    if (isinstance(max_memory_gb, (bool, np.bool_))
            or not isinstance(max_memory_gb, (int, float, np.integer, np.floating))
            or not np.isfinite(max_memory_gb) or max_memory_gb <= 0):
        raise ValueError("max_memory_gb must be a finite positive number")
    estimate = q ** 2 * 8 * 6
    available = psutil.virtual_memory().available
    budget = min(float(max_memory_gb) * 1024 ** 3, available * .6)
    if estimate > budget:
        raise ResourceUnavailable(
            f"Estimated dense affinity/spectral workspace {estimate} bytes "
            f"exceeds budget {int(budget)} bytes (q={q}); no approximation used"
        )
    return estimate
