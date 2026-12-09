"""Watts-only physical SINR and vectorized effective-gain rates."""
from __future__ import annotations

import numpy as np


def noise_power_w(config: dict) -> float:
    dbm = -174.0 + 10.0 * np.log10(float(config.get("bandwidth_hz", 20e6))) + float(config.get("noise_figure_db", 7.0))
    return float(10.0 ** ((dbm - 30.0) / 10.0))


def rates_from_gains(desired: np.ndarray, coupling: np.ndarray, powers: np.ndarray,
                     serving: np.ndarray, noise_w: float, bw: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (SINR, bit/s rates), shape (...,n_selected).

    coupling's serving-cell column includes residual intra-cell gain only.
    supports a single power vector or batches (...,n_bs); no state mutation.
    """
    d = np.asarray(desired, dtype=np.float64)
    c = np.asarray(coupling, dtype=np.float64)
    p = np.asarray(powers, dtype=np.float64)
    serving = np.asarray(serving, dtype=np.int64)
    if p.shape[-1] != c.shape[-1] or d.shape != (c.shape[-2],) or serving.shape != d.shape:
        raise ValueError("Inconsistent effective gain / power / serving shapes")
    if np.any(p < 0) or noise_w <= 0 or bw <= 0:
        raise ValueError("Require nonnegative powers and positive noise/bandwidth")
    signal = p[..., serving] * d
    denominator = p @ c.T + noise_w
    sinr = signal / denominator
    return sinr, float(bw) * np.log1p(sinr) / np.log(2.0)


def direct_sinr(H: np.ndarray, selected: np.ndarray, W: np.ndarray, powers: np.ndarray,
                noise_w: float) -> dict:
    """Independent explicit-stream reference calculation, intentionally loop-based."""
    n_bs, rank = selected.shape
    powers = np.asarray(powers, dtype=float)
    desired = np.zeros(n_bs * rank)
    intra = np.zeros_like(desired)
    inter = np.zeros_like(desired)
    for k in range(n_bs):
        for stream, ue in enumerate(selected[k]):
            index = k * rank + stream
            for j in range(n_bs):
                gains = np.abs(np.asarray(H[j, ue], dtype=np.complex128).conj() @ W[j]) ** 2
                weighted = powers[j] / W[j].shape[-1] * gains
                if j == k:
                    desired[index] = weighted[stream]
                    intra[index] = np.sum(np.delete(weighted, stream))
                else:
                    inter[index] += np.sum(weighted)
    return {"sinr": desired / (intra + inter + noise_w), "desired_w": desired, "intra_w": intra, "inter_w": inter}
