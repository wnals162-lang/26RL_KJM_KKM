"""Episode files with explicit complex representation, axes, and lazy HDF5 IO.

Python writes (time,bs,ue,antenna). MATLAB's HDF5 dimensions are reversed by
h5py; a producer/axis attribute, never a shape heuristic, identifies the axes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ARRAY_KEYS = ("bs_positions", "ue_positions", "serving_cell", "pathloss_db", "shadowing_db", "beta")
AXIS_ORDER = "time,bs,ue,antenna"
REVERSED_AXIS_ORDER = "antenna,ue,bs,time"


def _string(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def save_episode(path, episode: dict) -> None:
    """Write HDF5 (.h5/.hdf5) or NumPy (.npz); preserve all generating metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    H = np.asarray(episode["H"], dtype=np.complex64)
    _validate_shape(episode, H.shape)
    config_json = json.dumps(episode["config"], sort_keys=True)
    if path.suffix.lower() == ".npz":
        np.savez_compressed(path, H=H, **{key: episode[key] for key in ARRAY_KEYS},
                            seed=np.int64(episode["seed"]), episode_id=str(episode["episode_id"]),
                            config_json=config_json, axis_order=AXIS_ORDER)
        return
    if path.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("Use .h5, .hdf5, or .npz episode files")
    import h5py
    with h5py.File(path, "w") as file:
        chunks = (min(16, H.shape[0]),) + H.shape[1:]
        file.create_dataset("H_real", data=H.real, dtype="f4", chunks=chunks, compression="lzf")
        file.create_dataset("H_imag", data=H.imag, dtype="f4", chunks=chunks, compression="lzf")
        for key in ARRAY_KEYS:
            file.create_dataset(key, data=episode[key])
        file.attrs.update(format_version=1, producer="Python", axis_order=AXIS_ORDER,
                          episode_id=str(episode["episode_id"]), seed=int(episode["seed"]),
                          config_json=config_json, channel_convention="physical h; receive row is h.conj()")


def _validate_shape(episode: dict, H_shape: tuple) -> None:
    cfg = episode["config"]
    n_bs = int(cfg.get("n_bs", 7))
    n_ue = n_bs * int(cfg.get("ues_per_cell", 10))
    expected = (int(cfg.get("episode_slots", H_shape[0])), n_bs, n_ue, int(cfg.get("n_antennas", 8)))
    if tuple(H_shape) != expected:
        raise ValueError(f"Channel axes/shape mismatch: {H_shape} != {expected}")
    for key, shape in (("bs_positions", (n_bs, 3)), ("ue_positions", (n_ue, 3)),
                       ("serving_cell", (n_ue,)), ("beta", (n_bs, n_ue)),
                       ("pathloss_db", (n_bs, n_ue)), ("shadowing_db", (n_bs, n_ue))):
        if np.asarray(episode[key]).shape != shape:
            raise ValueError(f"{key} shape {np.asarray(episode[key]).shape} != {shape}")
    association = np.asarray(episode["serving_cell"])
    if np.any((association < 0) | (association >= n_bs)):
        raise ValueError("serving_cell must contain zero-based BS indices")


class HDF5Channels:
    """Read individual time slots without materializing the complete episode."""
    def __init__(self, file, axis_order: str):
        self._file = file
        self._reversed = axis_order == REVERSED_AXIS_ORDER
        if axis_order not in {AXIS_ORDER, REVERSED_AXIS_ORDER}:
            raise ValueError(f"Unknown channel axis_order {axis_order!r}")
        raw_shape = file["H_real"].shape
        self.shape = tuple(reversed(raw_shape)) if self._reversed else raw_shape
        self.dtype = np.dtype("complex64")
        self.ndim = 4

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            raw_item = (slice(None), slice(None), slice(None), int(item)) if self._reversed else int(item)
            value = self._file["H_real"][raw_item] + 1j * self._file["H_imag"][raw_item]
            return np.asarray(value.transpose(2, 1, 0) if self._reversed else value, dtype=np.complex64)
        if isinstance(item, slice):
            # Slices are useful for statistics; only their requested slots load.
            indices = range(*item.indices(self.shape[0]))
            return np.stack([self[t] for t in indices], axis=0) if indices else np.empty((0,) + self.shape[1:], np.complex64)
        return np.asarray(self)[item]

    def __array__(self, dtype=None, copy=None):
        data = self._file["H_real"][...] + 1j * self._file["H_imag"][...]
        if self._reversed:
            data = data.transpose(3, 2, 1, 0)
        return np.asarray(data, dtype=dtype or np.complex64)


class EpisodeLoader:
    """Context manager owning a lazy HDF5 episode and its file handle.

    Use `with EpisodeLoader(path) as episode: H_t = episode['H'][t]`.
    Closing is explicit to avoid Windows file handle retention.
    """
    def __init__(self, path):
        import h5py
        self.path = Path(path)
        self.file = h5py.File(self.path, "r")
        try:
            attrs = self.file.attrs
            axis_order = _string(attrs.get("axis_order", ""))
            matlab = _string(attrs.get("producer", "")) == "MATLAB"
            episode = {key: self.file[key][...] for key in ARRAY_KEYS}
            if matlab:
                for key in ARRAY_KEYS:
                    if key != "serving_cell":
                        episode[key] = episode[key].T
            episode["serving_cell"] = episode["serving_cell"].astype(np.int64).reshape(-1)
            episode.update(config=json.loads(_string(attrs["config_json"])), seed=int(np.asarray(attrs["seed"]).reshape(-1)[0]),
                           episode_id=_string(attrs["episode_id"]), axis_order=AXIS_ORDER,
                           H=HDF5Channels(self.file, axis_order))
            _validate_shape(episode, episode["H"].shape)
            self.episode = episode
        except Exception:
            self.file.close()
            raise

    def __enter__(self):
        return self.episode

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self):
        self.file.close()


def load_episode(path) -> dict:
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if _string(data["axis_order"].item()) != AXIS_ORDER:
                raise ValueError("Unsupported NPZ channel axis order")
            episode = {key: data[key] for key in ARRAY_KEYS}
            episode.update(H=data["H"].astype(np.complex64), config=json.loads(data["config_json"].item()),
                           seed=int(data["seed"]), episode_id=str(data["episode_id"].item()), axis_order=AXIS_ORDER)
        _validate_shape(episode, episode["H"].shape)
        return episode
    with EpisodeLoader(path) as episode:
        return {**episode, "H": np.asarray(episode["H"])}


def validate_manifest(manifest_path) -> dict:
    """Reject repeated episode IDs/seeds/files across or within split entries."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    seen_ids, seen_seeds, seen_files = set(), set(), set()
    for split, entries in manifest["splits"].items():
        for entry in entries:
            episode_id, seed = entry["episode_id"], int(entry["seed"])
            episode_path = (path.parent / entry["path"]).resolve()
            if episode_id in seen_ids or seed in seen_seeds or episode_path in seen_files:
                raise ValueError(f"Episode leakage or duplicate in {split}: {entry}")
            if not episode_path.exists():
                raise FileNotFoundError(episode_path)
            seen_ids.add(episode_id)
            seen_seeds.add(seed)
            seen_files.add(episode_path)
    return manifest
