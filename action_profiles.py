"""Predeclared joint power profiles, with exact ordered action identities.

The reduced-power banks are structural action spaces: their construction reads
no channel trajectories, teacher labels, validation values, or test results.
"""
from __future__ import annotations

import hashlib
from itertools import combinations,product
import json
from numbers import Integral

import numpy as np


def _profile_array(profiles):
    try:
        raw=np.asarray(profiles)
    except (TypeError,ValueError) as error:
        raise ValueError('joint_action_profiles must be a finite nonempty K-by-7 numeric matrix') from error
    if raw.ndim!=2 or raw.shape[0]<1 or raw.shape[1]!=7 or raw.dtype.kind not in 'fiu':
        raise ValueError('joint_action_profiles must be a finite nonempty K-by-7 numeric matrix')
    result=np.asarray(raw,dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError('joint_action_profiles must contain only finite powers')
    return result.copy()


def _controlled_indices(controlled_bs):
    raw=np.asarray(controlled_bs)
    if (raw.ndim!=1 or raw.dtype.kind not in 'iu' or len(raw)<1
            or np.any(raw<0) or np.any(raw>=7) or len(set(raw.tolist()))!=len(raw)):
        raise ValueError('controlled_bs must be an ordered nonempty list of unique BS indices in [0,6]')
    return raw.astype(int).tolist()


def profile_bank_digest(profiles):
    """Canonical ordered-value SHA256; never sort or round a profile bank."""
    rows=_profile_array(profiles)
    payload=json.dumps(dict(schema='joint_power_profiles_v1',profiles=rows.tolist()),
                       sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def validate_action_profiles(config,controlled_bs):
    """Return exact float64 rows or None for the legacy Cartesian action space."""
    profiles=config.get('joint_action_profiles')
    if profiles is None:
        return None
    rows=_profile_array(profiles)
    controlled=_controlled_indices(controlled_bs)
    levels=np.asarray(config['power_levels_w'],dtype=np.float64)
    maximum=float(config['p_max_w'])
    if (levels.ndim!=1 or not len(levels) or not np.isfinite(levels).all()
            or not np.isfinite(maximum) or maximum<=0):
        raise ValueError('Profile banks require finite physical power levels and positive Pmax')
    if not np.isin(rows,levels).all():
        raise ValueError('Every joint_action_profiles power must exactly match a physical power_levels_w value')
    if np.any(rows<0) or np.any(rows>maximum):
        raise ValueError('Profile powers must be within [0,Pmax]')
    if len(np.unique(rows,axis=0))!=len(rows):
        raise ValueError('joint_action_profiles must contain unique rows')
    if not np.any(np.all(rows==maximum,axis=1)):
        raise ValueError('joint_action_profiles requires an all-Pmax anchor')
    uncontrolled=[index for index in range(7) if index not in controlled]
    if np.any(rows[:,uncontrolled]!=maximum):
        raise ValueError('Uncontrolled BS profile powers must remain at Pmax')
    return rows


def make_reduced_power_profiles(config,max_reduced=2):
    """All-max first, followed by deterministic reduced-BS subsets and levels.

    Default three-level physical powers give 99 rows for up to two reduced BSs,
    and 379 for up to three. Configured controlled-BS and power-level order are
    preserved; each chosen BS takes any level strictly below physical Pmax.
    """
    configured=config.get('controlled_bs')
    controlled=_controlled_indices(list(range(7)) if configured is None else configured)
    if isinstance(max_reduced,bool) or not isinstance(max_reduced,Integral) or not 0<=max_reduced<=len(controlled):
        raise ValueError('max_reduced must be an integer between zero and the controlled BS count')
    maximum=float(config['p_max_w'])
    levels=np.asarray(config['power_levels_w'],dtype=float)
    if levels.ndim!=1 or not len(levels) or not np.isfinite(levels).all() or maximum not in levels:
        raise ValueError('Reduced-power profiles require finite levels containing physical Pmax')
    reduced=[float(value) for value in levels if value<maximum]
    rows=[np.full(7,maximum,dtype=float).tolist()]
    for count in range(1,int(max_reduced)+1):
        for subset in combinations(controlled,count):
            for values in product(reduced,repeat=count):
                row=np.full(7,maximum,dtype=float)
                row[list(subset)]=values
                rows.append(row.tolist())
    validate_action_profiles({**config,'joint_action_profiles':rows},controlled)
    return rows
