"""Fixed physical scaling and optional finite-horizon/UE-identity features.

Default features retain the original observation byte ordering. Optional
features are appended in this order: remaining physical-trace time, then the
selected global UE IDs in the same cell/stream order as the gains. History is
assembled by CellularEnv, oldest frame first and newest frame last. Protected
frames then append six current-state features and optionally two signed past
throughput budgets; these optional budgets never replace the original six.
"""
from numbers import Integral
import numpy as np

def observation_dimensions(config):
    """Return (original base, enriched frame, stacked observation) dimensions."""
    n_bs=int(config['n_bs'])
    n_selected=n_bs*int(config['rank'])
    base=n_selected*(n_bs+1)+n_bs*int(config['ues_per_cell'])+n_bs
    enriched=base+int(bool(config.get('observe_remaining_time',False)))
    enriched+=n_selected*int(bool(config.get('observe_selected_ue_ids',False)))
    protection_width=6+2*int(bool(config.get('observe_protection_budget',False)))
    enriched+=protection_width*int(bool(config.get('rate_protection',False)))
    history=config.get('observation_history',1)
    if isinstance(history,bool) or not isinstance(history,Integral) or history<1:
        raise ValueError('observation_history must be a positive integer')
    return base,enriched,enriched*int(history)

def enrich_observation(base,selected,config,remaining_time_fraction,protection_features=None):
    """Append configured features; no normalization is fitted on any dataset."""
    parts=[np.asarray(base,dtype=np.float32)]
    if config.get('observe_remaining_time',False):
        remaining=float(remaining_time_fraction)
        if not np.isfinite(remaining) or not 0<=remaining<=1:
            raise ValueError('Remaining physical-trace time must lie in [0,1]')
        parts.append(np.array([remaining],dtype=np.float32))
    if config.get('observe_selected_ue_ids',False):
        n_users=int(config['n_bs'])*int(config['ues_per_cell'])
        ids=np.asarray(selected,dtype=np.int64).reshape(-1)
        if ids.shape!=(int(config['n_bs'])*int(config['rank']),) or np.any(ids<0) or np.any(ids>=n_users):
            raise ValueError('Selected global UE IDs do not match the observation')
        parts.append(ids.astype(np.float32)/max(n_users-1,1))
    if config.get('rate_protection',False):
        features=np.asarray(protection_features,dtype=np.float32)
        width=8 if config.get('observe_protection_budget',False) else 6
        if features.shape!=(width,) or not np.isfinite(features).all():
            raise ValueError(f'Protection observation requires {width} finite current-state features')
        parts.append(features)
    return np.concatenate(parts).astype(np.float32,copy=False)

def build_observation(desired,coupling,selected,averages,previous_powers,noise_w,config):
    owners=np.repeat(np.arange(config['n_bs']),config['rank'])
    cross=coupling[np.arange(len(owners))[:,None],
        np.array([[j for j in range(config['n_bs']) if j!=k] for k in owners])]
    def gain(x):
        return np.clip(10*np.log10(np.maximum(x*config.get('reference_power_w',10.)/noise_w,1e-20))/40,-5,5)
    return np.concatenate([gain(desired),gain(cross).ravel(),
        np.log1p(averages)/3,np.log1p(averages[selected.ravel()])/3,
        previous_powers/config['p_max_w']]).astype(np.float32)
