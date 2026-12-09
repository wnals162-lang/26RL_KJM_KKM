"""Screenshot geometry: seven hexagonal sectors served by four physical sites.

Sector labels are 1..7; array and site indices are zero based. Sector TX rows
repeat their physical site's coordinates. The hexagon circumradius is ISD/3,
where ISD is the nearest PHYSICAL SITE separation, not sector-center distance.
Azimuth is degrees counterclockwise from the positive x axis.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np


SECTOR_TO_SITE = (0, 0, 2, 1, 1, 3, 0)
SECTOR_AZIMUTH_DEG = (0., 120., 240., 120., 240., 120., 240.)
SITE_LABELS = ('A', 'B', 'C', 'D')


def _positive(value, name, *, zero=False):
    value = float(value)
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f'{name} must be finite and '+('nonnegative' if zero else 'positive'))
    return value


def _ue_count(config):
    value = config.get('ues_per_cell', 20)
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError('ues_per_cell must be a positive integer; it counts UEs per sector')
    return int(value)


def hexagon_vertices(radius_m):
    """Counterclockwise flat-top hexagon vertices relative to its center."""
    radius = _positive(radius_m, 'radius_m')
    angles = np.arange(6)*np.pi/3
    return radius*np.column_stack((np.cos(angles), np.sin(angles)))


def inside_hexagon(relative_xy, radius_m, atol=1e-9):
    """Vectorized membership in the flat-top sector hexagon."""
    radius = _positive(radius_m, 'radius_m')
    xy = np.asarray(relative_xy, dtype=np.float64)
    if xy.shape[-1:] != (2,) or not np.isfinite(xy).all():
        raise ValueError('relative_xy must contain finite x,y pairs')
    x, y = np.abs(xy[..., 0]), np.abs(xy[..., 1])
    return ((y <= np.sqrt(3)*radius/2+atol) &
            (np.sqrt(3)*x+y <= np.sqrt(3)*radius+atol))


def make_topology(config=None):
    """Return the complete four-site/seven-sector geometry without mutation.

    ``cell_radius_m`` from older projects is deliberately not used: the current
    geometry is defined by ``site_isd_m`` and has radius ``site_isd_m/3``.
    Sector centers describe UE regions; they are not transmitter coordinates.
    """
    config = {} if config is None else config
    if config.get('n_bs', 7) != 7:
        raise ValueError('The screenshot topology requires seven sectors (n_bs=7)')
    isd = _positive(config.get('site_isd_m', 200.), 'site_isd_m')
    height = _positive(config.get('bs_height_m', 10.), 'bs_height_m')
    ue_height = _positive(config.get('ue_height_m', 1.5), 'ue_height_m')
    distance = _positive(config.get('min_distance_m', 10.), 'min_distance_m', zero=True)
    count = _ue_count(config)
    radius = isd/3
    if distance >= 2*radius:
        raise ValueError('min_distance_m leaves no area in a sector: require min_distance_m < 2*ISD/3')
    root_three = np.sqrt(3.)
    centers = radius*np.array([[0., 0.], [-1.5, root_three/2], [0., root_three],
        [1.5, root_three/2], [1.5, -root_three/2], [0., -root_three], [-1.5, -root_three/2]])
    site_xy = radius*np.array([[-1., 0.], [2., 0.], [.5, 1.5*root_three], [.5, -1.5*root_three]])
    sites = np.column_stack((site_xy, np.full(4, height)))
    mapping = np.asarray(SECTOR_TO_SITE, dtype=np.int64)
    transmitters = sites[mapping].copy()
    return dict(site_positions=sites, sector_positions=transmitters, bs_positions=transmitters.copy(),
                sector_centers=centers, sector_to_site=mapping,
                sector_azimuth_deg=np.asarray(SECTOR_AZIMUTH_DEG),
                hexagons=centers[:, None, :]+hexagon_vertices(radius)[None, :, :],
                sector_ids=np.arange(1, 8, dtype=np.int64), site_labels=SITE_LABELS,
                radius_m=radius, cell_radius_m=radius, site_isd_m=isd,
                n_sites=4, n_sectors=7, ues_per_sector=count, n_ues=7*count,
                bs_height_m=height, ue_height_m=ue_height, min_distance_m=distance,
                minimum_distance_definition='2D horizontal distance to every physical BS site')


def generate_topology(config=None):
    """Legacy-compatible sector-TX positions (7,3), including co-located rows."""
    return make_topology(config)['sector_positions']


def _validate_positions(positions, geometry):
    if positions is None:
        return
    supplied = np.asarray(positions, dtype=np.float64)
    expected = (geometry['site_positions'] if supplied.shape == (4, 3) else geometry['sector_positions'])
    if supplied.shape != expected.shape or not np.allclose(supplied, expected, rtol=0, atol=1e-9):
        raise ValueError('Supplied BS positions differ from the declared four-site/seven-sector geometry')


def generate_ue_positions(config=None, bs_positions=None, rng=None):
    """Uniform area sampling in each own hexagon, excluding all-site 2D disks.

    UE order is sector-major, with ``ues_per_cell`` consecutive UEs per sector.
    ``bs_positions`` may be the matching 4 physical sites or 7 sector TX rows.
    Rejection from a uniform rectangle preserves uniform AREA density after
    polygon membership and all-four-site minimum-distance conditioning.
    """
    config = {} if config is None else config
    geometry = make_topology(config)
    _validate_positions(bs_positions, geometry)
    rng = np.random.default_rng(0) if rng is None else rng
    radius, count = geometry['radius_m'], geometry['ues_per_sector']
    sites, minimum = geometry['site_positions'][:, :2], geometry['min_distance_m']
    maximum_draws = config.get('ue_sampling_max_draws', 1_000_000)
    if isinstance(maximum_draws, bool) or not isinstance(maximum_draws, Integral) or maximum_draws < 1:
        raise ValueError('ue_sampling_max_draws must be a positive integer')
    positions = []
    for center in geometry['sector_centers']:
        accepted, remaining, attempted = [], count, 0
        while remaining:
            if attempted >= maximum_draws:
                raise ValueError('UE rejection sampling found insufficient area; check minimum distance and sector size')
            draws = min(max(64, 2*remaining), maximum_draws-attempted)
            relative = rng.uniform([-radius, -np.sqrt(3)*radius/2], [radius, np.sqrt(3)*radius/2], (draws, 2))
            xy = relative+center
            squared_distance = np.sum((xy[:, None, :]-sites[None, :, :])**2, axis=-1)
            keep = inside_hexagon(relative, radius) & np.all(squared_distance >= minimum**2, axis=-1)
            found = xy[keep][:remaining]
            accepted.append(found)
            remaining -= len(found)
            attempted += draws
        positions.append(np.column_stack((np.concatenate(accepted), np.full(count, geometry['ue_height_m']))))
    return np.concatenate(positions)


def plot_topology(config=None, bs_positions=None, ue_positions=None, ax=None):
    """Plot actual sector polygons, four sites, boresights and optional UEs."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    geometry = make_topology(config)
    _validate_positions(bs_positions, geometry)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    radius = geometry['radius_m']
    colors = plt.get_cmap('tab10').colors
    if ue_positions is not None:
        ues = np.asarray(ue_positions, dtype=np.float64)
        if ues.shape != (geometry['n_ues'], 3) or not np.isfinite(ues).all():
            raise ValueError('Plot UE positions must match the configured seven-sector UE count')
    else:
        ues = None
    for sector, (polygon, center) in enumerate(zip(geometry['hexagons'], geometry['sector_centers'])):
        color = colors[sector]
        ax.add_patch(Polygon(polygon, closed=True, facecolor=color, edgecolor=color, alpha=.12, linewidth=1.6))
        ax.text(*center, str(sector+1), fontsize=17, weight='bold', ha='center', va='center', color=color)
        if ues is not None:
            selected = ues[sector*geometry['ues_per_sector']:(sector+1)*geometry['ues_per_sector']]
            ax.scatter(selected[:, 0], selected[:, 1], s=13, color=color, alpha=.8,
                       label='UEs (20 per sector)' if sector == 0 and geometry['ues_per_sector'] == 20 else
                             'UEs' if sector == 0 else None)
    for sector, (transmitter, azimuth) in enumerate(zip(geometry['sector_positions'], geometry['sector_azimuth_deg'])):
        direction = np.array([np.cos(np.deg2rad(azimuth)), np.sin(np.deg2rad(azimuth))])
        end = transmitter[:2]+.66*radius*direction
        ax.annotate('', xy=end, xytext=transmitter[:2],
                    arrowprops=dict(arrowstyle='-|>', color='#087f8c', linewidth=1.8))
        ax.text(*(end+.12*radius*direction), f'{azimuth:g}°', fontsize=8, ha='center', va='center', color='#087f8c')
    sites = geometry['site_positions']
    ax.scatter(sites[:, 0], sites[:, 1], marker='s', s=75, color='#153b40', zorder=5, label='Physical BS sites (4)')
    for label, site in zip(geometry['site_labels'], sites):
        ax.annotate('BS '+label, site[:2], xytext=(8, 8), textcoords='offset points', fontsize=10, weight='bold')
    all_xy = np.concatenate([geometry['hexagons'].reshape(-1, 2), sites[:, :2]])
    padding = .45*radius
    ax.set(xlim=(all_xy[:, 0].min()-padding, all_xy[:, 0].max()+padding),
           ylim=(all_xy[:, 1].min()-padding, all_xy[:, 1].max()+padding),
           xlabel='x (m)', ylabel='y (m)', aspect='equal',
           title=f"UMi: 4 physical sites / 7 sectors; ISD {geometry['site_isd_m']:g} m\n"
                 f"{geometry['ues_per_sector']} UEs/sector; hBS={geometry['bs_height_m']:g} m, hUE={geometry['ue_height_m']:g} m")
    ax.grid(alpha=.18); ax.legend(loc='upper right', fontsize=8, frameon=True)
    return ax
