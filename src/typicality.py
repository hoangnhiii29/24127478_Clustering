"""Linear typicality propagation and typicality-aware mode seeking."""

import numpy as np

from .dependency import build_dependency_matrix
from .utils import validate_leaders, validate_vector


def _validate_hierarchy(rho, leaders):
    """Validate strict density ascent, which also rules out directed cycles."""
    n = len(rho)
    rho = validate_vector(rho, "rho", n)
    leaders = validate_leaders(leaders, n)
    children = np.flatnonzero(leaders >= 0)
    if np.any(rho[leaders[children]] <= rho[children]):
        raise ValueError("Every dependency must lead to strictly higher density")
    return rho, leaders


def compute_typicality(rho, leaders, weights, *, allow_unit=False):
    """Solve T = B.T @ T + rho by density-ascending propagation.

    Parameters
    ----------
    rho : array-like of shape (n_samples,)
        Nonnegative point densities, not modified by propagation.
    leaders : integer array-like of shape (n_samples,)
        Strictly higher-density parent index, or -1 for roots.
    weights : array-like of shape (n_samples,)
        Dependency weights in (0, 1), with zero at roots.
    allow_unit : bool, default=False
        Explicitly admit unit weights for EXP05 similarity/uniform controls.
        A finite strict-density forest remains acyclic and has a unique
        solution even with unit weights; Appendix B's tail claim is not assumed.

    Returns
    -------
    ndarray of shape (n_samples,)
        Unnormalized typicalities; values can exceed one.

    Raises
    ------
    ValueError
        If vectors, weights or density ascent are invalid.

    Notes
    -----
    Equations (1)-(2), Theorems 1-2 and Algorithm 2. Strict density ascent
    ensures each child's typicality is complete before it reaches its leader.
    Sorting costs O(n log n); propagation after sorting costs O(n).
    """
    rho, leaders = _validate_hierarchy(rho, leaders)
    # This sparse validation checks weight/root conventions without inversion.
    build_dependency_matrix(leaders, weights, allow_unit=allow_unit)
    weights = np.asarray(weights, dtype=float)
    typicality = rho.copy()
    for i in np.argsort(rho, kind="stable"):
        j = leaders[i]
        if j >= 0:
            try:
                with np.errstate(over="raise", invalid="raise"):
                    typicality[j] += weights[i] * typicality[i]
            except FloatingPointError as error:
                raise ValueError("Typicality overflowed; density scale is too large") from error
    return typicality


def find_modes(rho, leaders, typicality):
    """Cut nonascending typicality edges and assign mode-centered sub-clusters.

    Parameters
    ----------
    rho : array-like of shape (n_samples,)
        Densities establishing the topological order.
    leaders : integer array-like of shape (n_samples,)
        Original dependency; never modified.
    typicality : array-like of shape (n_samples,)
        Original unnormalized typicalities, computed once before all cuts.

    Returns
    -------
    parents : ndarray of shape (n_samples,)
        Pruned dependency, -1 at original and newly created modes.
    roots : ndarray of shape (n_samples,)
        Mode index reached by each point.
    modes : ndarray of shape (n_modes,)
        Mode indices in ascending sample-index order.
    sub_labels : ndarray of shape (n_samples,)
        Consecutive labels in [0, n_modes).

    Raises
    ------
    ValueError
        For invalid vectors or nonascending density dependency.

    Notes
    -----
    Algorithm 2 keeps i -> j iff T[i] < T[j]. A reverse density sweep
    assigns each root in O(n) after sorting, without tracing each path anew.
    """
    rho, leaders = _validate_hierarchy(rho, leaders)
    typicality = validate_vector(typicality, "typicality", len(rho))
    parents = leaders.copy()
    children = np.flatnonzero(leaders >= 0)
    cut = children[typicality[children] >= typicality[leaders[children]]]
    parents[cut] = -1
    modes = np.flatnonzero(parents == -1)
    roots = np.full(len(rho), -1, dtype=np.intp)
    for i in np.argsort(rho, kind="stable")[::-1]:
        roots[i] = i if parents[i] == -1 else roots[parents[i]]
    mode_to_label = np.full(len(rho), -1, dtype=np.intp)
    mode_to_label[modes] = np.arange(len(modes))
    return parents, roots, modes, mode_to_label[roots]
