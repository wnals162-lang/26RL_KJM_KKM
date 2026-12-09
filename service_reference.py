"""Immutable independent all-Pmax greedy-PF per-UE service references.

Only explicit preparation may run the reference environment. Training/evaluation
consumers call load_reference, which requires a complete prebuilt cache. A cache
is one atomic NPZ containing both provenance and the full actual-SE trajectory;
it never substitutes an action-dependent candidate or reschedules a counterfactual.
Consumers must reveal only causally elapsed reference rows to observations.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from . import ROOT

VERSION=1
REFERENCE_FIELDS=('n_bs','ues_per_cell','n_antennas','rank','p_max_w','reference_power_w',
    'bandwidth_hz','noise_figure_db','pf_alpha','pf_initial_se','pf_epsilon')
IMPLEMENTATION_FILES=('umi/channel.py','umi/antenna.py','umi/topology.py','umi/service_reference.py',
    'simulation_core/configuration.py','simulation_core/environment/cellular_env.py','simulation_core/environment/pf_scheduler.py',
    'simulation_core/environment/precoding.py','simulation_core/environment/effective_channel.py','simulation_core/environment/sinr.py')


def _json(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)
def _digest(value):return hashlib.sha256(_json(value).encode()).hexdigest()
def _text(value):return value.decode('utf-8') if isinstance(value,bytes) else str(value)


def _sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _io_path(path):
    value=os.path.abspath(os.fspath(path))
    if os.name=='nt' and not value.startswith('\\\\?\\'):
        value=('\\\\?\\UNC\\'+value[2:]) if value.startswith('\\\\') else ('\\\\?\\'+value)
    return Path(value)


def _source_hashes():return {name:_sha(ROOT/name) for name in IMPLEMENTATION_FILES}


def _array_sha(value,dtype=None):
    array=np.ascontiguousarray(value,dtype=dtype)
    digest=hashlib.sha256()
    digest.update(str(array.dtype).encode());digest.update(_json(list(array.shape)).encode());digest.update(array.tobytes())
    return digest.hexdigest()


def _channel_identity(episode):
    channels=episode['H'];shape=tuple(channels.shape)
    file=getattr(channels,'_file',None)
    if file is not None and 'channel_complex64_sha256' in file.attrs:
        value=_text(file.attrs['channel_complex64_sha256'])
        if (not bool(file.attrs.get('episode_complete',False)) or len(value)!=64 or
            any(letter not in '0123456789abcdef' for letter in value)):
            raise ValueError('Service reference requires a complete HDF5 channel identity')
        return dict(shape=list(shape),complex64_sha256=value,
            identity_method='completed HDF5 channel digest; owning study separately seals file bytes')
    digest=hashlib.sha256()
    for slot in range(shape[0]):digest.update(np.ascontiguousarray(channels[slot],dtype=np.complex64).tobytes())
    return dict(shape=list(shape),complex64_sha256=digest.hexdigest(),identity_method='complete complex64 channel trajectory')


def _reference_config(config):
    from simulation_core.configuration import load_config
    resolved=load_config(**dict(config))
    fields={key:resolved[key] for key in REFERENCE_FIELDS}
    return fields


def reference_identity(config,episode):
    fields=_reference_config(config);channel=_channel_identity(episode)
    expected=(int(fields['n_bs']),int(fields['n_bs'])*int(fields['ues_per_cell']),int(fields['n_antennas']))
    if len(channel['shape'])!=4 or tuple(channel['shape'][1:])!=expected:
        raise ValueError('Service reference channel axes differ from physical configuration')
    geometry={name:_array_sha(episode[name]) for name in ('bs_positions','ue_positions','serving_cell','beta') if name in episode}
    identity=dict(version=VERSION,method='independent all-Pmax greedy PF',episode_id=str(episode['episode_id']),
        seed=int(episode['seed']),channel=channel,geometry=geometry,reference_configuration=fields,
        scheduler='greedy',reset_seed=int(episode['seed']),implementation_sha256=_source_hashes())
    return identity,_digest(identity)


def _location(config,episode,cache_root):
    directory=cache_root if cache_root is not None else config.get('service_reference_root')
    if not directory:raise ValueError('A prebuilt service_reference_root is required')
    identity,key=reference_identity(config,episode)
    root=Path(directory).resolve()
    # The complete 256-bit key is validated inside the NPZ. Short filenames
    # avoid the Windows long-hash temporary path failure in earlier versions.
    return root/(key[:20]+'.npz'),identity,key


def _validated(values,identity):
    actual=np.asarray(values,dtype=np.float64)
    shape=(identity['channel']['shape'][0],identity['channel']['shape'][2])
    if actual.shape!=shape or not np.isfinite(actual).all() or np.any(actual<0):
        raise ValueError('Service reference actual-SE array has invalid shape or entries')
    actual=actual.copy();actual.flags.writeable=False
    return actual


def _load(path,identity,key):
    with np.load(_io_path(path),allow_pickle=False) as stored:
        if int(stored['format_version'])!=VERSION or _text(stored['cache_key'].item())!=key:
            raise ValueError('Service reference cache key/version differs')
        if json.loads(_text(stored['identity_json'].item()))!=identity:
            raise ValueError('Service reference provenance differs')
        values=_validated(stored['actual_se'],identity)
        if _text(stored['actual_se_sha256'].item())!=_array_sha(values):
            raise ValueError('Service reference array checksum changed')
    return values


def load_reference(config,episode,cache_root=None):
    """Read a complete reference only; missing data never launches a rollout."""
    path,identity,key=_location(config,episode,cache_root)
    if not _io_path(path).is_file():
        raise FileNotFoundError('Prebuild this episode service reference before training/evaluation: '+str(path))
    return _load(path,identity,key)


def _compute(config,episode,identity):
    from simulation_core.environment.cellular_env import CellularEnv
    fields=dict(identity['reference_configuration']);maximum=float(fields['p_max_w'])
    # Construct a minimal PHY/PF configuration so policy guard/observation,
    # reward, training horizon and learned power resolution cannot enter it.
    cfg=dict(fields,episode_slots=identity['channel']['shape'][0],power_levels_w=[maximum],
        rate_protection=False,fixed_maximum_warmup=False,controlled_bs=None,
        joint_action_profiles=[[maximum]*int(fields['n_bs'])],observation_history=1,
        observe_remaining_time=False,observe_selected_ue_ids=False,observe_protection_budget=False)
    env=CellularEnv(cfg,episode=episode,model='C',action_mode='power',scheduler='greedy')
    values=[]
    try:
        env.reset(seed=identity['reset_seed'])
        for slot in range(identity['channel']['shape'][0]):
            _,_,terminated,truncated,info=env.step(np.full(int(fields['n_bs']),maximum))
            if truncated or bool(terminated)!=(slot==identity['channel']['shape'][0]-1):
                raise ValueError('Service reference must cover the complete physical episode')
            if not np.array_equal(info['powers'],np.full(int(fields['n_bs']),maximum)):
                raise ValueError('Service reference must execute all-sector Pmax at every slot')
            values.append(np.asarray(info['actual_se'],float))
    finally:env.close()
    return _validated(np.asarray(values),identity)


def ensure_reference(config,episode,cache_root=None):
    """Explicitly prepare one immutable reference, or validate an existing one."""
    path,identity,key=_location(config,episode,cache_root)
    target=_io_path(path)
    if target.exists():return _load(path,identity,key)
    actual=_compute(config,episode,identity)
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent,prefix='r_',suffix='.tmp',delete=False) as handle:
            temporary=Path(handle.name)
            np.savez_compressed(handle,actual_se=actual,actual_se_sha256=np.asarray(_array_sha(actual)),
                identity_json=np.asarray(_json(identity)),cache_key=np.asarray(key),format_version=np.int64(VERSION))
            handle.flush();os.fsync(handle.fileno())
        try:os.link(temporary,target)
        except FileExistsError:pass  # another complete identical computation won
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)
    return _load(path,identity,key)


def prepare_service_references(config,episodes,cache_root):
    """Return auditable cache records after explicit independent preparation."""
    rows=[]
    for episode in episodes:
        values=ensure_reference(config,episode,cache_root)
        path,identity,key=_location(config,episode,cache_root)
        rows.append(dict(episode_id=identity['episode_id'],seed=identity['seed'],cache_key=key,
            cache_file=path.name,cache_sha256=_sha(_io_path(path)),shape=list(values.shape),
            actual_se_sha256=_array_sha(values),reference_configuration=identity['reference_configuration']))
    return rows
