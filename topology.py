"""Seven regular hexagons and uniform area UE placement."""
from __future__ import annotations

import numpy as np


def hexagon_vertices(radius_m: float) -> np.ndarray:
    """Flat-top hexagon vertices, counterclockwise, without closing duplicate."""
    angles = np.arange(6) * np.pi / 3
    return radius_m * np.column_stack((np.cos(angles), np.sin(angles)))


def inside_hexagon(relative_xy: np.ndarray, radius_m: float, atol: float = 1e-9) -> np.ndarray:
    """Membership for a flat-top regular hexagon of circumradius radius_m."""
    xy = np.asarray(relative_xy, dtype=np.float64)
    x, y = np.abs(xy[..., 0]), np.abs(xy[..., 1])
    return (y <= np.sqrt(3) * radius_m / 2 + atol) & (
        np.sqrt(3) * x + y <= np.sqrt(3) * radius_m + atol
    )


def generate_topology(config: dict) -> np.ndarray:
    """Return BS xyz coordinates (7,3); central index 0, then CCW neighbors."""
    if int(config.get("n_bs", 7)) != 7:
        raise ValueError("This first-tier topology requires exactly seven BSs")
    radius = float(config.get("cell_radius_m", 300.0))
    if radius <= 0:
        raise ValueError("cell_radius_m must be positive")
    angles = np.pi / 6 + np.arange(6) * np.pi / 3
    xy = np.vstack((np.zeros((1, 2)), np.sqrt(3) * radius * np.column_stack((np.cos(angles), np.sin(angles)))))
    return np.column_stack((xy, np.full(7, float(config.get("bs_height_m", 25.0)))))


def generate_ue_positions(config: dict, bs_positions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Uniform conditional on hexagon membership and minimum serving-BS range.

    The proposal is uniform on a rectangle. Rejection leaves uniform density
    over the hexagon minus the excluded central disk, rather than uniform radius.
    UE IDs are contiguous by serving cell.
    """
    radius = float(config.get("cell_radius_m", 300.0))
    min_distance = float(config.get("min_distance_m", 35.0))
    n_ue = int(config.get("ues_per_cell", 10))
    if not 0 <= min_distance < radius or n_ue < 1:
        raise ValueError("Require 0 <= minimum distance < radius and positive UE count")
    positions = []
    for center in np.asarray(bs_positions):
        accepted: list[np.ndarray] = []
        remaining = n_ue
        attempts = 0
        while remaining:
            draws = max(32, 2 * remaining)
            xy = rng.uniform([-radius, -np.sqrt(3) * radius / 2], [radius, np.sqrt(3) * radius / 2], (draws, 2))
            keep = inside_hexagon(xy, radius) & (np.linalg.norm(xy, axis=1) >= min_distance)
            found = xy[keep][:remaining]
            accepted.append(found)
            remaining -= len(found)
            attempts += draws
            if attempts > 10_000_000:
                raise ValueError("UE rejection sampling did not converge; check geometry")
        local_xy = np.concatenate(accepted, axis=0) + center[:2]
        positions.append(np.column_stack((local_xy, np.full(n_ue, float(config.get("ue_height_m", 1.5))))))
    return np.concatenate(positions, axis=0)


def plot_topology(config: dict, bs_positions: np.ndarray, ue_positions: np.ndarray, ax=None):
    """Plot actual cell boundaries, BSs, UEs, and indices; return matplotlib Axes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 6.2))
    vertices = hexagon_vertices(float(config.get("cell_radius_m", 300.0)))
    per_cell = int(config.get("ues_per_cell", 10))
    for k, center in enumerate(bs_positions):
        color = "#d36b24" if k == 0 else "#267298"
        ax.add_patch(Polygon(vertices + center[:2], fill=True, facecolor=color, edgecolor=color, alpha=0.13, linewidth=1.5))
        ax.scatter(center[0], center[1], marker="^", s=75, color=color, label="Main BS" if k == 0 else ("Neighbor BS" if k == 1 else None))
        sl = slice(k * per_cell, (k + 1) * per_cell)
        ax.scatter(ue_positions[sl, 0], ue_positions[sl, 1], s=14, color=color, label="UE" if k == 0 else None)
        ax.annotate(str(k), center[:2], xytext=(6, 6), textcoords="offset points")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="Seven-cell hexagonal MU-MIMO network", aspect="equal")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    return ax
