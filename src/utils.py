"""Shared input validation for the sparse TANGO pipeline."""

from numbers import Integral

import numpy as np
from scipy import sparse


def validate_integer(value, name, minimum=1, maximum=None):
    """Validate an integer parameter, excluding booleans.

    Parameters
    ----------
    value : int
        Parameter to check.
    name : str
        Parameter name for error messages.
    minimum, maximum : int or None
        Inclusive bounds; None means no upper bound.

    Returns
    -------
    int
        Validated value.

    Raises
    ------
    ValueError
        If the type or bounds are invalid.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return int(value)


def validate_data(X):
    """Return a finite real numeric feature array.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Input observations. No normalization is performed.

    Returns
    -------
    ndarray of shape (n_samples, n_features)
        Float64 representation, without modifying the input.

    Raises
    ------
    ValueError
        For empty, nonnumeric, complex, nonfinite or nonmatrix inputs.
    """
    array = np.asarray(X)
    if (array.ndim != 2 or 0 in array.shape
            or array.dtype.kind not in "iuf"):
        raise ValueError("X must be a nonempty two-dimensional real numeric array")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("X must not contain NaN or infinity")
    return array


def validate_similarity(A):
    """Validate a sparse undirected similarity graph (Definition 1).

    Parameters
    ----------
    A : scipy sparse matrix of shape (n_samples, n_samples)
        Symmetric, finite, nonnegative graph with zero diagonal.

    Returns
    -------
    csr_matrix
        Canonical sparse representation.

    Raises
    ------
    ValueError
        If a graph invariant is violated. Symmetry tolerance is 1e-12.
    """
    if not sparse.issparse(A) or A.ndim != 2:
        raise ValueError("A must be a sparse square similarity matrix")
    if A.shape[0] == 0 or A.shape[0] != A.shape[1] or np.iscomplexobj(A.data):
        raise ValueError("A must be a nonempty real square matrix")
    A = sparse.csr_matrix(A, dtype=float, copy=True)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    if not np.isfinite(A.data).all() or np.any(A.data < 0):
        raise ValueError("A must have finite nonnegative similarities")
    if np.any(A.diagonal() != 0):
        raise ValueError("A must have zero diagonal")
    difference = A - A.T
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-12:
        raise ValueError("A must be symmetric")
    return A


def validate_vector(values, name, n, nonnegative=True):
    """Validate a real finite vector used by a pipeline stage.

    Parameters
    ----------
    values : array-like of shape (n,)
        Density, typicality or weights.
    name : str
        Diagnostic name.
    n : int
        Required length.
    nonnegative : bool, default=True
        Whether negative entries are forbidden.

    Returns
    -------
    ndarray of shape (n,)
        Validated float64 vector.

    Raises
    ------
    ValueError
        For invalid shape, type, range or nonfinite entries.
    """
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real vector of length {n}")
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (nonnegative and np.any(values < 0)):
        raise ValueError(f"{name} must contain finite nonnegative values")
    return values


def validate_leaders(leaders, n):
    """Validate parent indices, using -1 for roots.

    Parameters
    ----------
    leaders : integer array-like of shape (n,)
        One leader index per point, or -1.
    n : int
        Number of points.

    Returns
    -------
    ndarray of shape (n,)
        Integer parent vector. Acyclicity is checked separately via density.

    Raises
    ------
    ValueError
        For noninteger, out-of-range or self-referencing indices.
    """
    leaders = np.asarray(leaders)
    if leaders.shape != (n,) or leaders.dtype.kind not in "iu":
        raise ValueError("leaders must be an integer vector")
    if np.any(leaders < -1) or np.any(leaders >= n):
        raise ValueError("leaders indices must be -1 or valid point indices")
    if np.any(leaders == np.arange(n)):
        raise ValueError("A point cannot be its own leader")
    return leaders.astype(np.intp, copy=False)
