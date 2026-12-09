"""Reproducible episode-level path loss, shadowing and Rayleigh channels."""
from __future__ import annotations

import numpy as np

from .topology import generate_topology, generate_ue_positions


def pathloss_and_gain(config: dict, bs_positions: np.ndarray, ue_positions: np.ndarray,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return path loss incl. shadow (dB), fixed shadow (dB), power gain beta."""
    d0 = float(config.get("reference_distance_m", 1.0))
    fc = float(config.get("carrier_hz", 3.5e9))
    if d0 <= 0 or fc <= 0:
        raise ValueError("Reference distance and carrier frequency must be positive")
    distances = np.linalg.norm(np.asarray(bs_positions)[:, None, :] - np.asarray(ue_positions)[None, :, :], axis=-1)
    reference_loss_db = 20 * np.log10(4 * np.pi * d0 * fc / 299_792_458.0)
    shadow = rng.normal(0.0, float(config.get("shadow_std_db", 6.0)), distances.shape)
    loss = reference_loss_db + 10 * float(config.get("pathloss_exponent", 3.5)) * np.log10(np.maximum(distances, d0) / d0) + shadow
    return loss, shadow, 10.0 ** (-loss / 10.0)


def complex_normal(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """CN(0,I), real and imaginary component variance 1/2."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)


def generate_episode(config: dict, seed: int, episode_id: str = "train_000") -> dict:
    """Create all BS-to-all-UE physical channel vectors, shape (T,BS,UE,M).

    H contains h, not h^H. Therefore receive rows are H.conj(). Large-scale
    amplitude sqrt(beta) is applied exactly once, after small-scale recursion.
    RNG is private to this episode and does not touch NumPy's global RNG.
    """
    rng = np.random.default_rng(int(seed))
    bs = generate_topology(config)
    ue = generate_ue_positions(config, bs, rng)
    pathloss, shadowing, beta = pathloss_and_gain(config, bs, ue, rng)
    steps = int(config.get("episode_slots", 1000))
    n_antennas = int(config.get("n_antennas", 8))
    rho = float(config.get("rho", 0.95))
    if steps < 1 or n_antennas < 1 or not 0 <= rho <= 1:
        raise ValueError("Require positive slots/antennas and 0 <= rho <= 1")
    shape = (len(bs), len(ue), n_antennas)
    small = complex_normal(rng, shape)
    channels = np.empty((steps,) + shape, dtype=np.complex64)
    amplitude = np.sqrt(beta)[..., None]
    innovation_scale = np.sqrt(max(0.0, 1 - rho * rho))
    for t in range(steps):
        if t:
            small = rho * small + innovation_scale * complex_normal(rng, shape)
        channels[t] = amplitude * small
    return {
        "H": channels,
        "bs_positions": bs,
        "ue_positions": ue,
        "serving_cell": np.repeat(np.arange(len(bs)), int(config.get("ues_per_cell", 10))).astype(np.int64),
        "pathloss_db": pathloss,
        "shadowing_db": shadowing,
        "beta": beta,
        "seed": int(seed),
        "episode_id": str(episode_id),
        "config": dict(config),
        "axis_order": "time,bs,ue,antenna",
    }


def save_episode(path, episode: dict) -> None:
    """Compatibility import; canonical storage implementation is channel_loader."""
    from .channel_loader import save_episode as _save_episode
    _save_episode(path, episode)


def generate_dataset(config: dict, output_dir, split_seeds: dict[str, list[int]]) -> dict:
    """Save independent episode files and a manifest, rejecting seed leakage."""
    import json
    from pathlib import Path
    from .channel_loader import save_episode

    all_seeds = [int(seed) for seeds in split_seeds.values() for seed in seeds]
    if len(all_seeds) != len(set(all_seeds)):
        raise ValueError("Episode seeds must be unique across train/validation/test")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"format_version": 1, "axis_order": "time,bs,ue,antenna", "splits": {}}
    for split, seeds in split_seeds.items():
        entries = []
        for index, seed in enumerate(seeds):
            episode_id = f"{split}_{index:04d}"
            path = root / split / f"{episode_id}.h5"
            save_episode(path, generate_episode(config, seed, episode_id))
            entries.append({"episode_id": episode_id, "seed": int(seed), "path": str(path.relative_to(root)).replace("\\", "/")})
        manifest["splits"][split] = entries
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
