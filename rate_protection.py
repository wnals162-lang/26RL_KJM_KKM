"""Independent full-power reference trajectories and constrained teacher choice.

References evolve their own PF averages and previous precoders on the same
physical channels. A candidate policy never supplies PF state to this module.
Only a current-slot pair is exposed in the protected observation.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from numbers import Integral
import os
from pathlib import Path
import tempfile

import numpy as np


_REFERENCE_CACHE = {}
_REFERENCE_VERSION = 1
_PHYSICAL_FIELDS = (
    'n_bs', 'ues_per_cell', 'n_antennas', 'rank', 'bandwidth_hz',
    'noise_figure_db', 'p_max_w', 'pf_alpha', 'pf_initial_se', 'pf_epsilon',
    'reference_power_w', 'p_ref_w', 'max_exhaustive_groups',
)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def reference_cache_key(config, episode):
    """Hash episode identity, physical/PF settings and small physical metadata.

    Positions/beta are tiny compared with H. First/last channel fingerprints
    also distinguish manually edited channel fixtures without reading a lazy
    full episode merely to determine its identity.
    """
    fields = {key: config[key] for key in _PHYSICAL_FIELDS if key in config}
    identity = dict(version=_REFERENCE_VERSION,
                    episode_id=str(episode.get('episode_id', 'unknown')),
                    seed=int(episode.get('seed', 0)),
                    shape=list(episode['H'].shape), physical=fields,
                    scheduler=str(config.get('_reference_scheduler', 'greedy')),
                    reset_seed=int(config.get('_reference_reset_seed', episode.get('seed', 0))))
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True,
                                     default=_json_default).encode('utf-8'))
    for name in ('bs_positions', 'ue_positions', 'serving_cell', 'beta'):
        if name in episode:
            value = np.ascontiguousarray(episode[name])
            digest.update(name.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
    for index in sorted({0, int(episode['H'].shape[0])-1}):
        value = np.ascontiguousarray(episode['H'][index])
        digest.update(value.tobytes())
    return digest.hexdigest()


def _validated_reference(network, main, slots, cache_key):
    network = np.asarray(network, dtype=np.float64)
    main = np.asarray(main, dtype=np.float64)
    if network.shape != (slots,) or main.shape != (slots,):
        raise ValueError('Reference trajectory length differs from the physical episode')
    if not np.isfinite(network).all() or not np.isfinite(main).all() or np.any(network < 0) or np.any(main < 0):
        raise ValueError('Invalid full-power reference rates')
    network = network.copy()
    main = main.copy()
    network.flags.writeable = main.flags.writeable = False
    return dict(network_se=network, main_se=main, cache_key=cache_key)


def _save_reference(result,target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=result['cache_key']+'.', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, network_se=result['network_se'], main_se=result['main_se'],
                                cache_key=np.asarray(result['cache_key']), format_version=np.int64(_REFERENCE_VERSION))
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def compute_reference(config, episode):
    """Return cached independent full-episode all-Pmax network/main SE arrays.

    Disk caching is opt-in. Atomic replacement prevents readers from seeing
    partial files; array validation rejects stale or incomplete cache entries.
    Artificial training time limits and policy observation settings do not
    affect the baseline. The lazy import prevents an environment import cycle.
    """
    from simulation_core.configuration import load_config
    cfg = load_config(**config)
    cache_key = reference_cache_key(cfg, episode)
    directory = cfg.get('protection_reference_dir')
    target = Path(directory) / (cache_key + '.npz') if directory else None
    if cache_key in _REFERENCE_CACHE:
        result = _REFERENCE_CACHE[cache_key]
        if target is not None and not target.exists():
            _save_reference(result,target)
        return result
    slots = int(episode['H'].shape[0])
    if target is not None and target.exists():
        try:
            with np.load(target, allow_pickle=False) as stored:
                if str(stored['cache_key'].item()) != cache_key:
                    raise ValueError('Incorrect reference cache identity')
                result = _validated_reference(stored['network_se'], stored['main_se'], slots, cache_key)
            _REFERENCE_CACHE[cache_key] = result
            return result
        except (OSError, ValueError, KeyError, EOFError):
            # A damaged optional cache can safely be regenerated from channels.
            pass
    from .cellular_env import CellularEnv
    reference_cfg = dict(cfg, rate_protection=False, controlled_bs=None,
                         observe_remaining_time=False, observe_selected_ue_ids=False,
                         observe_protection_budget=False,
                         observation_history=1)
    reference_cfg.pop('time_limit_slots', None)
    baseline = CellularEnv(reference_cfg, episode=episode, model='C', action_mode='power',
                           scheduler=cfg.get('_reference_scheduler', 'greedy'))
    baseline.reset(seed=int(cfg.get('_reference_reset_seed', episode.get('seed', 0))))
    network, main = np.empty(slots), np.empty(slots)
    try:
        for slot in range(slots):
            _, _, terminated, truncated, info = baseline.step(np.full(7, cfg['p_max_w']))
            network[slot] = np.sum(info['per_cell_se'])
            main[slot] = info['per_cell_se'][0]
            if truncated or terminated != (slot == slots-1):
                raise AssertionError('Reference must cover the full physical episode')
    finally:
        baseline.close()
    result = _validated_reference(network, main, slots, cache_key)
    if target is not None:
        _save_reference(result,target)
    _REFERENCE_CACHE[cache_key] = result
    return result


def choose_protected_teacher_action(per_cell_se, powers, reference_network_se,
                                    reference_main_se, minimum_rate_ratio=.95,
                                    minimum_main_rate_ratio=.90):
    """Minimize power among current feasible actions; report explicit fallback.

    A fallback minimizes summed normalized threshold shortfalls, then prefers
    higher main-cell SE and lower total power. These current-slot tests cannot
    guarantee episode-level constraints under evolving policy-specific PF.
    """
    return _choose_required_action(per_cell_se, powers,
        float(minimum_rate_ratio)*float(reference_network_se),
        float(minimum_main_rate_ratio)*float(reference_main_se),
        reference_network_se, reference_main_se)


def _choose_required_action(per_cell_se, powers, required_network, required_main,
                            reference_network_se, reference_main_se):
    """Choose against explicit requirements without mutating any PF/budget state."""
    se, powers = np.asarray(per_cell_se, float), np.asarray(powers, float)
    if se.ndim != 2 or se.shape[1] != 7 or powers.shape != se.shape or not len(se):
        raise ValueError('Teacher requires aligned candidate-by-seven SE/power arrays')
    if not np.isfinite(se).all() or not np.isfinite(powers).all():
        raise ValueError('Teacher candidates must be finite')
    network, main = se.sum(axis=1), se[:, 0]
    feasible = (network >= required_network) & (main >= required_main)
    total_power = powers.sum(axis=1)
    if np.any(feasible):
        candidates = np.flatnonzero(feasible)
        index = candidates[np.lexsort((-network[candidates], total_power[candidates]))[0]]
        return int(index), False
    shortfall = (np.maximum(required_network-network, 0)/max(float(reference_network_se), 1e-30)
                 + np.maximum(required_main-main, 0)/max(float(reference_main_se), 1e-30))
    index = np.lexsort((total_power, -main, shortfall))[0]
    return int(index), True


def protection_teacher_targets(cfg):
    """Resolve optional training margins while retaining the evaluation floors."""
    from simulation_core.configuration import protection_training_targets
    network, main = protection_training_targets(cfg)
    if any(not np.isfinite(value) or not 0 < value <= 1 for value in (network, main)):
        raise ValueError('Teacher training targets must be finite ratios in (0,1]')
    return dict(network=network, main=main)


def select_protected_teacher_action(per_cell_se, powers, ref_network_se, ref_main_se,
                                   cfg, *, protection_stats=None, remaining_slots=None):
    """Select instantaneous or causal cumulative-budget teacher actions.

    The cumulative heuristic repays past measured throughput debt over a bounded
    recovery horizon, or spends an accumulated surplus. It reads only current
    reference rates and already measured aggregate statistics, never future
    reference trajectories. Neither mode provides a rollout rate guarantee.
    """
    mode = cfg.get('protected_teacher_mode', 'instantaneous')
    if mode not in ('instantaneous', 'cumulative_budget'):
        raise ValueError('Unknown protected_teacher_mode')
    targets = protection_teacher_targets(cfg)
    references = dict(network=float(ref_network_se), main=float(ref_main_se))
    if any(not np.isfinite(value) or value < 0 for value in references.values()):
        raise ValueError('Teacher reference rates must be finite and nonnegative')
    required = {name: targets[name]*value for name, value in references.items()}
    if mode == 'cumulative_budget':
        if not isinstance(protection_stats, Mapping):
            raise ValueError('Cumulative teacher requires protection_stats')
        if (isinstance(remaining_slots, bool) or not isinstance(remaining_slots, Integral)
                or remaining_slots < 1):
            raise ValueError('Cumulative teacher requires positive integer remaining_slots')
        recovery = cfg.get('teacher_recovery_horizon', 50)
        if isinstance(recovery, bool) or not isinstance(recovery, Integral) or recovery < 1:
            raise ValueError('teacher_recovery_horizon must be a positive integer')
        horizon = max(1, min(int(recovery), int(remaining_slots)))
        for name in ('network', 'main'):
            try:
                actual = float(protection_stats[name+'_se_sum'])
                reference = float(protection_stats['reference_'+name+'_se_sum'])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError('Cumulative teacher requires measured aggregate SE sums') from error
            if not np.isfinite([actual, reference]).all() or min(actual, reference) < 0:
                raise ValueError('Cumulative teacher aggregate SE sums must be finite and nonnegative')
            budget = actual - targets[name]*reference
            required[name] = max(0., required[name] - budget/horizon)
    return _choose_required_action(per_cell_se, powers, required['network'], required['main'],
                                   references['network'], references['main'])
