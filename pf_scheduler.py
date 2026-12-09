"""Synchronous group-based PF scheduling, with independent reference baselines."""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np

from .precoding import zf_precoder
from .sinr import noise_power_w


def estimate_interference(H: np.ndarray, serving_cell: np.ndarray, previous_powers: np.ndarray,
                          previous_precoders: np.ndarray | None) -> np.ndarray:
    """Current channels with a frozen previous-slot transmit covariance.

    At the first slot the covariance is P_j/M I. No currently scheduled cell
    is allowed to change another cell's interference estimate.
    """
    n_bs, n_ue, n_antennas = H.shape
    h = np.asarray(H, dtype=np.complex128)
    powers = np.asarray(previous_powers, dtype=np.float64)
    if previous_precoders is None:
        from_bs = powers[:, None] * np.sum(np.abs(h) ** 2, axis=-1) / n_antennas
    else:
        old_W = np.asarray(previous_precoders, dtype=np.complex128)
        projection = np.einsum("jua,jal->jul", h.conj(), old_W, optimize=True)
        from_bs = powers[:, None] * np.sum(np.abs(projection) ** 2, axis=-1) / old_W.shape[-1]
    mask = np.arange(n_bs)[:, None] != np.asarray(serving_cell)[None, :]
    return np.sum(from_bs * mask, axis=0)


def group_pf_scores(H_cell: np.ndarray, groups: np.ndarray, avg_se: np.ndarray,
                    interference_w: np.ndarray, reference_power_w: float, noise_w: float,
                    epsilon: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Batch-score candidate groups, recomputing all selected users' ZF rates.

    groups contains global UE IDs; H_cell has all global UEs for one BS.
    Returns group score and candidate beams, shapes (G,), (G,M,L).
    """
    groups = np.asarray(groups, dtype=np.int64)
    h = np.asarray(H_cell[groups], dtype=np.complex128)
    beams = zf_precoder(h)
    projections = np.einsum("gla,gav->glv", h.conj(), beams, optimize=True)
    gains = np.abs(projections) ** 2
    desired = np.diagonal(gains, axis1=-2, axis2=-1)
    # Retain intra interference even for a rank-deficient candidate group.
    intra = gains.copy()
    diag = np.arange(groups.shape[-1])
    intra[:, diag, diag] = 0
    power_per_stream = reference_power_w / groups.shape[-1]
    sinr = power_per_stream * desired / (interference_w[groups] + noise_w + power_per_stream * intra.sum(axis=-1))
    se = np.log1p(sinr) / np.log(2.0)
    return np.sum(se / (np.asarray(avg_se)[groups] + epsilon), axis=-1), beams


def schedule(H: np.ndarray, avg_se: np.ndarray, previous_powers: np.ndarray,
             previous_precoders: np.ndarray | None, config: dict, method: str = "greedy",
             slot: int = 0, rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Select exactly rank unique UEs per cell and return normalized ZF beams.

    UE ordering is cell-major and increasing global UE ID. Every cell observes
    the same frozen previous powers and precoders. Greedy needs 10+9+8+7=34
    candidate group evaluations per cell for the default rank, batched by size.
    """
    n_bs = int(config.get("n_bs", 7))
    per_cell = int(config.get("ues_per_cell", 10))
    n_antennas = int(config.get("n_antennas", 8))
    rank = int(config.get("rank", 4))
    if not 1 <= rank <= min(n_antennas, per_cell):
        raise ValueError("rank must be within [1,min(n_antennas,ues_per_cell)]")
    if np.shape(H) != (n_bs, n_bs * per_cell, n_antennas) or np.shape(avg_se) != (n_bs * per_cell,):
        raise ValueError("Channel/average throughput shape does not match config")
    aliases = {"greedy_pf": "greedy", "greedy_mumimo_pf": "greedy", "round_robin": "round_robin", "rr": "round_robin", "topk": "topk_pf", "top_k_pf": "topk_pf", "exhaustive_pf": "exhaustive"}
    method = aliases.get(method, method)
    rng = np.random.default_rng(0) if rng is None else rng
    serving = np.repeat(np.arange(n_bs), per_cell)
    interference = estimate_interference(H, serving, previous_powers, previous_precoders)
    reference_power = float(config.get("reference_power_w", config.get("p_ref_w", config.get("p_max_w", 10.0))))
    noise = noise_power_w(config)
    epsilon = float(config.get("pf_epsilon", 1e-8))
    selected = np.empty((n_bs, rank), dtype=np.int64)
    for k in range(n_bs):
        candidates = np.arange(k * per_cell, (k + 1) * per_cell)
        def score(groups):
            return group_pf_scores(H[k], np.asarray(groups), avg_se, interference, reference_power, noise, epsilon)[0]
        if method == "greedy":
            chosen: list[int] = []
            available = candidates.copy()
            for _ in range(rank):
                groups = np.column_stack((np.tile(np.asarray(chosen, dtype=np.int64), (len(available), 1)), available))
                best = int(np.argmax(score(groups)))
                chosen.append(int(available[best]))
                available = np.delete(available, best)
        elif method == "topk_pf":
            scores = score(candidates[:, None])
            chosen = candidates[np.argsort(-scores, kind="stable")[:rank]].tolist()
        elif method == "exhaustive":
            if comb(per_cell, rank) > int(config.get("max_exhaustive_groups", 100_000)):
                raise ValueError("Exhaustive scheduling exceeds configured group limit")
            groups = np.asarray(list(combinations(candidates.tolist(), rank)), dtype=np.int64)
            chosen = groups[int(np.argmax(score(groups)))].tolist()
        elif method == "round_robin":
            chosen = candidates[(slot * rank + np.arange(rank)) % per_cell].tolist()
        elif method == "random":
            chosen = rng.choice(candidates, size=rank, replace=False).tolist()
        else:
            raise ValueError(f"Unknown scheduler {method!r}")
        selected[k] = np.sort(chosen)
    physical_channels = np.stack([H[k, selected[k]] for k in range(n_bs)])
    W = zf_precoder(physical_channels)
    return selected, W
