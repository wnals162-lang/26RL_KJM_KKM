"""Numerically stable, column-normalized zero-forcing precoding."""
from __future__ import annotations

import numpy as np


def zf_precoder(h_vectors: np.ndarray) -> np.ndarray:
    """Physical vectors (...,L,M) -> column-normalized W (...,M,L).

    Normalize each user's row before solving to avoid conditioning being driven
    by path-loss disparities. Diagonal row scaling changes only the unnormalized
    column amplitudes, so normalized ZF beam directions are unchanged.
    Use a small Hermitian Gram solve after row scaling. Check its inverse
    residual and fall back to an SVD pseudoinverse for degenerate/ill-conditioned
    groups. The common full-row-rank case avoids repeated SVDs in PF search.
    """
    h = np.asarray(h_vectors, dtype=np.complex128)
    if h.ndim < 2 or h.shape[-2] > h.shape[-1]:
        raise ValueError("ZF requires L <= M and shape (...,L,M)")
    row_norm = np.linalg.norm(h, axis=-1, keepdims=True)
    if np.any(row_norm <= np.finfo(float).tiny):
        raise ValueError("Cannot form a beam for a zero channel vector")
    receive = (h / row_norm).conj()
    gram = receive @ receive.conj().swapaxes(-1, -2)
    try:
        raw = np.linalg.solve(gram, receive).conj().swapaxes(-1, -2)
        residual = np.max(np.abs(receive @ raw - np.eye(h.shape[-2])), axis=(-2, -1))
        unstable = (residual > 1e-9) | ~np.isfinite(residual)
        if np.any(unstable):
            # Boolean batch indexing works for both scalar and batched inputs.
            if raw.ndim == 2:
                raw = np.linalg.pinv(receive, rcond=1e-12)
            else:
                raw[unstable] = np.linalg.pinv(receive[unstable], rcond=1e-12)
    except np.linalg.LinAlgError:
        raw = np.linalg.pinv(receive, rcond=1e-12)
    col_norm = np.linalg.norm(raw, axis=-2, keepdims=True)
    if np.any(col_norm <= np.finfo(float).tiny):
        raise ValueError("Degenerate precoding column")
    return raw / col_norm


def rzf_precoder(h_vectors: np.ndarray, regularization: float = 1e-2) -> np.ndarray:
    """Optional normalized RZF; regularization operates on row-normalized H."""
    h = np.asarray(h_vectors, dtype=np.complex128)
    if regularization < 0:
        raise ValueError("RZF regularization must be nonnegative")
    norms = np.linalg.norm(h, axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero channel vector")
    receive = (h / norms).conj()
    hermitian = receive.conj().swapaxes(-1, -2)
    gram = receive @ hermitian
    raw = hermitian @ np.linalg.solve(gram + regularization * np.eye(h.shape[-2]), np.broadcast_to(np.eye(h.shape[-2]), gram.shape))
    return raw / np.linalg.norm(raw, axis=-2, keepdims=True)
