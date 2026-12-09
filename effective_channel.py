"""Per-slot action-independent gains, after current scheduling and precoding."""
from __future__ import annotations

import numpy as np


def compute_effective_gains(H: np.ndarray, selected: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return desired (BS*L,), coupling (BS*L,BS), retaining residual intra.

    selected rows sorted by global UE ID, W columns in the exact same order.
    H stores physical vectors. No large-scale gain multiplier is applied here.
    """
    n_bs, rank = selected.shape
    users = selected.reshape(-1)
    # projected[j,q,l] = h_{j,user(q)}^H w_{j,l}
    projected = np.einsum("jqa,jal->jql", np.asarray(H[:, users], dtype=np.complex128).conj(), W, optimize=True)
    stream_gains = np.abs(projected) ** 2 / rank
    coupling = stream_gains.sum(axis=-1).T
    serving = np.repeat(np.arange(n_bs), rank)
    streams = np.tile(np.arange(rank), n_bs)
    q = np.arange(len(users))
    desired = stream_gains[serving, q, streams]
    # Sum other streams directly. Subtracting desired from a total would lose
    # the tiny intra-cell residue to catastrophic cancellation.
    for k in range(n_bs):
        for l in range(rank):
            index = k * rank + l
            coupling[index, k] = np.sum(np.delete(stream_gains[k, index], l))
    return desired, coupling


def cross_cell_gains(coupling: np.ndarray, serving: np.ndarray) -> np.ndarray:
    """Drop each UE's serving-cell column, preserving ascending interferer IDs."""
    c = np.asarray(coupling)
    mask = np.arange(c.shape[-1])[None, :] != np.asarray(serving)[:, None]
    return c[mask].reshape(c.shape[0], c.shape[1] - 1)
