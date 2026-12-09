"""Stream new UMi episodes to legacy-compatible HDF5 with guarded resumption.

Completed episodes are never overwritten. A split manifest is committed only
after every episode is complete and metadata-validated. TEST generation needs
the owning run's selection lock, independently of orchestration checks.
"""
from __future__ import annotations

import hashlib
import json
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np

from .channel import prepare_episode, iter_channel_blocks

AXIS_ORDER = 'time,bs,ue,antenna'
ARRAY_KEYS = ('bs_positions', 'ue_positions', 'serving_cell', 'pathloss_db', 'shadowing_db', 'beta')
GEOMETRY_KEYS = ('site_positions', 'sector_to_site', 'sector_centers', 'sector_azimuth_deg', 'site_los')


def _plain(value):
    if isinstance(value, dict):return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):return value.tolist()
    if isinstance(value, np.generic):return value.item()
    if isinstance(value, Path):return str(value)
    return value


def _json(value):
    return json.dumps(_plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def _text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def _save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(_plain(value), indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def _read_rows(path):
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, list):raise ValueError(f'UMi split manifest must be a list: {path}')
    return value


def _contained(root, path):
    resolved = path.resolve()
    if root not in resolved.parents:
        raise ValueError('Episode path escapes the new UMi data root; old bank aliases are forbidden')
    return resolved


def _test_guard(root):
    if not (root.parent/'selection_locked.json').is_file():
        raise ValueError('Fresh TEST generation/merge requires selection_locked.json before TEST is opened')


def _public_metadata(prepared):
    excluded = {'H', 'config', 'seed', 'episode_id', 'axis_order'}
    return {key: value for key, value in prepared.items() if key not in excluded and not key.startswith('_')}


def _check_arrays(metadata, config):
    sectors, users = int(config['n_bs']), int(config['n_bs'])*int(config['ues_per_cell'])
    if sectors != 7:raise ValueError('UMi dataset requires seven sectors')
    shapes = dict(bs_positions=(7, 3), ue_positions=(users, 3), serving_cell=(users,),
        pathloss_db=(7, users), shadowing_db=(7, users), beta=(7, users), site_positions=(4, 3),
        sector_to_site=(7,), sector_centers=(7, 2), sector_azimuth_deg=(7,), site_los=(4, users))
    for key, shape in shapes.items():
        if key not in metadata or np.asarray(metadata[key]).shape != shape:
            raise ValueError(f'Missing/incorrect UMi metadata shape for {key}; expected {shape}')
        if not np.isfinite(np.asarray(metadata[key])).all():raise ValueError(f'Nonfinite UMi metadata: {key}')
    if not np.array_equal(metadata['serving_cell'], np.repeat(np.arange(7), int(config['ues_per_cell']))):
        raise ValueError('UMi serving_cell order must be sector-major')
    mapping = np.asarray(metadata['sector_to_site'])
    if mapping.dtype.kind not in 'iu' or not np.array_equal(mapping, [0, 0, 2, 1, 1, 3, 0]):
        raise ValueError('UMi sector-to-site mapping differs from the four-site geometry')
    if not np.array_equal(metadata['bs_positions'], np.asarray(metadata['site_positions'])[mapping]):
        raise ValueError('Sector TX coordinates must equal their physical site coordinates')
    if not isinstance(metadata.get('channel_metadata'), dict):raise ValueError('Require explicit channel model metadata')


def _metadata_from_file(file):
    keys = json.loads(_text(file.attrs['public_array_keys_json']))
    metadata = {key: file[key][...] for key in keys}
    metadata.update(json.loads(_text(file.attrs['public_other_metadata_json'])))
    return metadata


def _validate_episode(path, seed, episode_id, split, request=None):
    with h5py.File(path, 'r') as file:
        attrs = file.attrs
        if (int(attrs.get('format_version', -1)) != 1 or _text(attrs.get('producer', '')) != 'Python' or _text(attrs.get('axis_order', '')) != AXIS_ORDER or
                int(attrs.get('umi_stream_format_version', -1)) != 1 or not bool(attrs.get('episode_complete', False))):
            raise ValueError('Existing episode lacks completed Python UMi streaming metadata; it will not be overwritten')
        if int(attrs['seed']) != seed or _text(attrs['episode_id']) != episode_id or _text(attrs['split']) != split:
            raise ValueError('Existing UMi episode identity differs')
        config = json.loads(_text(attrs['config_json']))
        requested = json.loads(_text(attrs['request_config_json']))
        if request is not None and requested != _plain(request):raise ValueError('Existing episode request configuration differs')
        if _hash(config) != _text(attrs['config_sha256']) or _hash(requested) != _text(attrs['request_config_sha256']):
            raise ValueError('Existing episode configuration hash differs')
        if any(key not in config or config[key] != value for key, value in requested.items()):
            raise ValueError('Resolved UMi configuration differs from its original request')
        shape = (int(config['episode_slots']), 7, 7*int(config['ues_per_cell']), int(config['n_antennas']))
        if int(attrs.get('completed_slots', -1)) != shape[0]:raise ValueError('Existing UMi episode is incomplete')
        for key in ('H_real', 'H_imag'):
            dataset = file[key]
            if (dataset.shape != shape or dataset.dtype != np.dtype('float32') or
                    dataset.chunks != (1,)+shape[1:] or dataset.compression != 'lzf'):
                raise ValueError('Existing UMi channel shape, dtype, chunk layout or compression differs')
        metadata = _metadata_from_file(file)
        _check_arrays(metadata, config)
        if _hash(metadata) != _text(attrs['public_metadata_sha256']):raise ValueError('Existing UMi public metadata hash differs')
        if json.loads(_text(attrs['channel_metadata_json'])) != _plain(metadata['channel_metadata']):
            raise ValueError('Existing UMi channel model metadata differs')
        channel_hash = _text(attrs.get('channel_complex64_sha256', ''))
        if len(channel_hash) != 64 or any(letter not in '0123456789abcdef' for letter in channel_hash):
            raise ValueError('Existing UMi episode lacks its completed channel digest')
        return dict(shape=list(shape), config_sha256=_hash(config), request_config_sha256=_hash(requested))


def _write_episode(path, config, seed, episode_id, split):
    prepared = prepare_episode(config, seed, episode_id)
    resolved = _plain(prepared['config'])
    if int(prepared['seed']) != seed or str(prepared['episode_id']) != episode_id:
        raise ValueError('Channel preparation returned the wrong episode identity')
    if prepared.get('axis_order') != AXIS_ORDER:raise ValueError('Channel preparation returned incorrect axes')
    if any(key not in resolved or resolved[key] != value for key, value in _plain(config).items()):
        raise ValueError('Channel preparation changed an explicitly requested configuration value')
    metadata = _public_metadata(prepared)
    _check_arrays(metadata, resolved)
    shape = (int(resolved['episode_slots']), 7, 7*int(resolved['ues_per_cell']), int(resolved['n_antennas']))
    arrays = {key: value for key, value in metadata.items() if isinstance(value, np.ndarray)}
    other = {key: value for key, value in metadata.items() if key not in arrays}
    temporary = path.with_suffix(path.suffix+'.tmp')
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    try:
        with h5py.File(temporary, 'w') as file:
            real = file.create_dataset('H_real', shape=shape, dtype='f4', chunks=(1,)+shape[1:], compression='lzf')
            imaginary = file.create_dataset('H_imag', shape=shape, dtype='f4', chunks=(1,)+shape[1:], compression='lzf')
            for key, value in arrays.items():file.create_dataset(key, data=value)
            file.attrs.update(format_version=1, umi_stream_format_version=1, producer='Python', axis_order=AXIS_ORDER,
                episode_id=episode_id, seed=seed, split=split, config_json=_json(resolved), config_sha256=_hash(resolved),
                request_config_json=_json(config), request_config_sha256=_hash(config),
                public_array_keys_json=_json(sorted(arrays)), public_other_metadata_json=_json(other),
                channel_metadata_json=_json(metadata['channel_metadata']), public_metadata_sha256=_hash(metadata),
                channel_convention='physical h; receive row is h.conj(); large-scale amplitude applied once',
                episode_complete=False, completed_slots=0)
            cursor = 0
            for indices, values in iter_channel_blocks(prepared, block_slots=int(config.get('channel_block_slots', 32))):
                if (not isinstance(indices, slice) or indices.start != cursor or indices.step not in (None, 1) or
                        indices.stop is None or not cursor < indices.stop <= shape[0]):
                    raise ValueError('Channel blocks must cover every slot contiguously once')
                block = np.asarray(values, dtype=np.complex64)
                if block.shape != (indices.stop-cursor,)+shape[1:] or not np.isfinite(block).all():
                    raise ValueError('Channel block has incorrect shape or nonfinite values')
                real[indices] = block.real; imaginary[indices] = block.imag
                digest.update(np.ascontiguousarray(block).tobytes())
                cursor = indices.stop
            if cursor != shape[0]:raise ValueError('Channel block stream ended before the complete physical episode')
            file.attrs.update(completed_slots=cursor, episode_complete=True, channel_complex64_sha256=digest.hexdigest())
        _validate_episode(temporary, seed, episode_id, split, request=config)
        temporary.replace(path)
    finally:
        if temporary.exists():temporary.unlink()
    return _validate_episode(path, seed, episode_id, split, request=config)


def generate_split(cfg, data_root, split, seeds):
    """Create/resume only this new split, committing its manifest after success."""
    if split not in {'train', 'validation', 'test'}:raise ValueError('Unknown dataset split')
    root = Path(data_root).resolve()
    if split == 'test':_test_guard(root)
    seeds = list(seeds)
    if (not seeds or any(isinstance(seed, bool) or not isinstance(seed, Integral) for seed in seeds) or
            len(set(seeds)) != len(seeds)):
        raise ValueError('Split seeds must be a nonempty sequence of unique integers')
    seeds = [int(seed) for seed in seeds]
    declared = cfg.get(split+'_channel_seeds')
    if declared is not None and list(declared) != seeds:raise ValueError('Seeds differ from the declared configuration')
    manifest = root/f'manifest_{split}.json'
    previous = None
    if manifest.exists():
        previous = _read_rows(manifest)
        if [row['seed'] for row in previous] != seeds:raise ValueError('Existing split manifest declares different seeds')
        for index, row in enumerate(previous):
            identifier = f'{split}_{index:03d}_seed{seeds[index]}'
            if row['split'] != split or row['episode_id'] != identifier or row['path'] != f'{split}/{identifier}.h5':
                raise ValueError('Existing split manifest identity/path differs')
    for other in {'train', 'validation', 'test'}-{split}:
        path = root/f'manifest_{other}.json'
        if path.exists() and set(seeds)&{int(row['seed']) for row in _read_rows(path)}:
            raise ValueError('Channel seed leakage between dataset splits')
    rows = []
    for index, seed in enumerate(seeds):
        identifier = f'{split}_{index:03d}_seed{seed}'
        relative = f'{split}/{identifier}.h5'
        path = _contained(root, root/relative)
        details = (_validate_episode(path, seed, identifier, split, request=cfg) if path.exists() else
                   _write_episode(path, cfg, seed, identifier, split))
        rows.append(dict(split=split, episode_id=identifier, seed=seed, path=relative, **details))
    if previous is not None and previous != rows:raise ValueError('Existing split manifest metadata differs')
    _save_json(manifest, rows)
    return rows


def merge_manifests(data_root, include_test=False):
    """Merge only explicit new split manifests; aliases to old banks are refused."""
    root = Path(data_root).resolve()
    if include_test:_test_guard(root)
    elif (root/'manifest_test.json').exists():
        raise ValueError('TEST manifest already exists; use include_test=True after selection')
    rows = []
    for split in ('train', 'validation')+(('test',) if include_test else ()):
        values = _read_rows(root/f'manifest_{split}.json')
        if not values:raise ValueError('Require a nonempty '+split+' manifest')
        for index, row in enumerate(values):
            identifier = f"{split}_{index:03d}_seed{int(row['seed'])}"
            relative = f'{split}/{identifier}.h5'
            if row['split'] != split or row['episode_id'] != identifier or row['path'] != relative:
                raise ValueError('Split manifest identity/path differs from the new UMi generation convention')
            details = _validate_episode(_contained(root, root/relative), int(row['seed']), identifier, split)
            if any(row.get(key) != value for key, value in details.items()):raise ValueError('Manifest metadata differs from episode')
        rows.extend(values)
    if (len({row['seed'] for row in rows}) != len(rows) or len({row['episode_id'] for row in rows}) != len(rows)
            or len({row['path'] for row in rows}) != len(rows)):
        raise ValueError('Dataset manifest has channel seed/identity/file leakage')
    _save_json(root/'manifest.json', rows)
    return rows
