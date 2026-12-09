"""Fixed-scale causal actor and centralized-state feature frames.

This module reads one current physical scheduling state and past measured UE
statistics. It never accesses a channel trajectory, fits a normalizer, stacks
history, or mutates either input. ResearchEnv owns episode-local history.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np


def _finite(value,shape,name,*,nonnegative=True):
    array=np.asarray(value,dtype=float)
    if array.shape!=shape or not np.isfinite(array).all() or (nonnegative and np.any(array<0)):
        raise ValueError(f'{name} must have finite entries and shape {shape}')
    return array


def build_features(system,config,previous):
    """Return (seven local frames, global frame, feature-order metadata).

    Every selected or candidate UE identity is a global zero-based ID scaled by
    U-1. PF averages and weights precede the action. Previous SINR/interference
    are last-slot measurements, with an explicit measured mask for UEs that
    were not scheduled. Incoming/outgoing Top-K lists exclude the owning cell.
    """
    mode=config.get('state_mode','base')
    top_k=config.get('top_k',2)
    if mode not in ('base','enriched'):
        raise ValueError('state_mode must be base or enriched')
    if isinstance(top_k,bool) or not isinstance(top_k,Integral) or not 0<=top_k<=6:
        raise ValueError('top_k must be an integer in [0,6]')
    selected=np.asarray(system['selected'])
    if selected.ndim!=2 or selected.shape[0]!=7 or selected.shape[1]<1 or selected.dtype.kind not in 'iu':
        raise ValueError('selected must be seven nonempty groups of integer UE IDs')
    rank=selected.shape[1]
    q=7*rank
    avg=np.asarray(system['avg_pre'],dtype=float)
    if avg.ndim!=1 or len(avg)%7 or len(avg)<7 or not np.isfinite(avg).all() or np.any(avg<0):
        raise ValueError('avg_pre must be a finite nonnegative full-UE vector for seven cells')
    n_users=len(avg)
    users_per_cell=n_users//7
    if (np.any(selected<0) or np.any(selected>=n_users)
            or np.any(selected//users_per_cell!=np.arange(7)[:,None])
            or len(np.unique(selected))!=q):
        raise ValueError('Selected UE IDs must be unique and owned by their corresponding cell')
    weights=_finite(system['weights'],(n_users,),'weights')
    owners=np.asarray(system['owners'])
    if owners.shape!=(q,) or not np.array_equal(owners,np.repeat(np.arange(7),rank)):
        raise ValueError('owners must follow the selected cell-major stream order')
    desired=_finite(system['desired'],(q,),'desired')
    coupling=_finite(system['coupling'],(q,7),'coupling')
    powers=_finite(system['previous_powers'],(7,),'previous_powers')
    maximum=float(system.get('p_max_w',config.get('p_max_w',10.)))
    reference=float(system.get('reference_power_w',config.get('reference_power_w',maximum)))
    noise=float(system['noise_w'])
    if any(not np.isfinite(x) or x<=0 for x in (maximum,reference,noise)):
        raise ValueError('Maximum/reference power and noise must be finite and positive')
    if np.any(powers>maximum):
        raise ValueError('Previous powers must lie within the physical BS power limit')
    slot=int(system['slot'])
    n_slots=int(system['n_slots'])
    if n_slots<1 or not 0<=slot<n_slots:
        raise ValueError('Feature frames require a current physical slot within the episode')
    remaining=(n_slots-slot)/n_slots
    prev_sinr=_finite(previous.get('sinr',np.zeros(n_users)),(n_users,),'previous sinr')
    prev_interference=_finite(previous.get('interference_w',np.zeros(n_users)),(n_users,),'previous interference')
    measured=_finite(previous.get('measured',np.zeros(n_users)),(n_users,),'previous measured')
    if np.any(measured>1):
        raise ValueError('Previous measured mask must lie in [0,1]')
    prev_cell=_finite(previous.get('per_cell_se',np.zeros(7)),(7,),'previous per-cell SE')
    service=None
    if config.get('service_guard_enabled',False):
        from .service import service_statistics
        reference_avg=_finite(system.get('reference_avg_pre'),(n_users,),'reference_avg_pre')
        service=service_statistics(avg,reference_avg,config)
        streak=_finite(system.get('off_streak'),(7,),'off_streak')
        power_mask=np.asarray(system.get('power_action_mask'),dtype=bool)
        if power_mask.shape!=(7,len(config['power_levels_w'])) or not power_mask.any(-1).all():
            raise ValueError('Service observation requires a nonempty legal power mask per sector')
        ratio_clip=float(config.get('service_observation_ratio_clip',2.))
        if not np.isfinite(ratio_clip) or ratio_clip<=0:raise ValueError('service_observation_ratio_clip must be positive')
        streak_scale=config.get('max_off_slots',2)
        if isinstance(streak_scale,bool) or not isinstance(streak_scale,Integral) or streak_scale<0:
            raise ValueError('max_off_slots must be a nonnegative integer for service observation scaling')
        streak_scale=max(1,streak_scale)
        hysteresis=config.get('recovery_rule','off_streak')=='service_hysteresis'
        if hysteresis:
            recovery=np.asarray(system.get('recovery_active'))
            bounds=np.asarray(system.get('power_bounds'),float)
            if recovery.dtype.kind!='b' or recovery.shape!=(7,) or bounds.shape!=(7,2) or not np.isfinite(bounds).all():
                raise ValueError('Service hysteresis observation needs causal recovery flags and power bounds')
            if np.any(bounds[:,0]<0) or np.any(bounds[:,1]>maximum) or np.any(bounds[:,1]<=bounds[:,0]):
                raise ValueError('Invalid causal continuous power bounds')

        def ratio_feature(value):
            return np.clip(value,0,ratio_clip)/ratio_clip
    channel=None
    if mode=='enriched' or 'candidate_ues' in system:
        channel=np.asarray(system['H'])
        if channel.ndim!=3 or channel.shape[:2]!=(7,n_users) or not np.isfinite(channel).all():
            raise ValueError('H must contain only current channels with axes (7,UE,antenna)')

    def gain(value):
        return np.clip(10*np.log10(np.maximum(np.asarray(value)*reference/noise,1e-20))/40,-5,5)

    def previous_sinr(ids):
        return np.log2(1+prev_sinr[ids])/10

    def previous_interference(ids):
        return np.log1p(prev_interference[ids]/noise)/np.log(10.)/4

    predicted_sinr=desired*reference/(coupling@powers+noise)
    current_pf=np.log2(1+predicted_sinr)*weights[selected.ravel()]
    coupling_cells=coupling.reshape(7,rank,7)
    desired_cells=desired.reshape(7,rank)
    metric_cells=current_pf.reshape(7,rank)
    local_rows=[]
    feature_names=None
    feature_blocks=None
    incoming_ids=[]
    outgoing_ids=[]
    for cell in range(7):
        ids=selected[cell]
        others=np.array([index for index in range(7) if index!=cell],dtype=int)
        incoming_strength=np.mean(coupling_cells[cell][:,others]*powers[others],axis=0)
        incoming=others[np.argsort(-incoming_strength,kind='stable')[:int(top_k)]]
        incoming_ids.append(incoming)
        pieces=[]
        names=[]
        blocks=[]

        def add(name,value):
            array=np.asarray(value,dtype=float)
            start=sum(piece.size for piece in pieces)
            pieces.append(array.reshape(-1))
            blocks.append(dict(name=name,start=start,stop=start+array.size,shape=list(array.shape)))
            if array.ndim==0:
                names.append(name)
            else:
                names.extend(name+'['+','.join(map(str,index))+']' for index in np.ndindex(array.shape))

        add('direct_gain',gain(desired_cells[cell]))
        add('intra_gain',gain(coupling_cells[cell,:,cell]))
        add('incoming_gain',gain(coupling_cells[cell][:,incoming].T))
        add('incoming_cell_id',incoming/6)
        add('previous_sinr',previous_sinr(ids))
        add('previous_interference',previous_interference(ids))
        add('previous_measured',measured[ids])
        add('selected_pf_average',np.log1p(avg[ids])/3)
        add('current_pf_metric',np.log1p(metric_cells[cell])/5)
        add('selected_global_ue_id',ids/max(n_users-1,1))
        add('previous_own_power',powers[cell]/maximum)
        add('own_cell_id',cell/6)
        add('remaining_time',remaining)
        if mode=='enriched':
            outgoing_strength=np.mean(coupling_cells[others,:,cell],axis=1)
            outgoing=others[np.argsort(-outgoing_strength,kind='stable')[:int(top_k)]]
            outgoing_ids.append(outgoing)
            own_ues=np.arange(cell*users_per_cell,(cell+1)*users_per_cell)
            add('outgoing_gain',gain(coupling_cells[outgoing,:,cell]))
            add('outgoing_victim_cell_id',outgoing/6)
            add('own_all_ue_pf_average',np.log1p(avg[own_ues])/3)
            add('own_all_ue_channel_gain',gain(np.sum(np.abs(channel[cell,own_ues])**2,axis=-1)))
            add('previous_cell_se',prev_cell[cell]/40)
        if 'candidate_ues' in system:
            _append_joint_candidates(add,system,cell,channel,avg,n_users,rank,
                                     gain,previous_sinr,previous_interference,measured)
        if service is not None:
            own=np.arange(cell*users_per_cell,(cell+1)*users_per_cell)
            add('service_own_ue_ratio',ratio_feature(service['ue_ratios'][own]))
            add('service_own_ue_deficit',service['ue_deficits'][own])
            add('service_own_sector_ratio',ratio_feature(service['sector_ratios'][cell]))
            add('service_own_sector_deficit',service['sector_deficits'][cell])
            add('service_neighbor_cell_id',others/6)
            add('service_neighbor_sector_ratio',ratio_feature(service['sector_ratios'][others]))
            add('service_neighbor_sector_deficit',service['sector_deficits'][others])
            add('service_neighbor_previous_power',powers[others]/maximum)
            if hysteresis:
                add('service_recovery_active',float(recovery[cell]))
                add('service_power_bounds',bounds[cell]/maximum)
                own_mbps=avg[own]*float(config['bandwidth_hz'])/1e6
                add('service_own_p05_ema_mbps',np.percentile(own_mbps,5)/10.)
            else:
                add('service_own_off_streak',min(streak[cell],streak_scale)/streak_scale)
            add('service_legal_power_mask',power_mask[cell].astype(float))
        local_rows.append(np.concatenate(pieces))
        if feature_names is None:
            feature_names=names
            feature_blocks=blocks
        elif names!=feature_names:
            raise ValueError('All agents must have the same local feature schema')
    local=np.asarray(local_rows,dtype=np.float32)
    global_parts=[local.reshape(-1),gain(desired),gain(coupling).reshape(-1),
                  np.log1p(avg)/3,powers/maximum,np.array([remaining])]
    global_frame=np.concatenate(global_parts).astype(np.float32)
    if not np.isfinite(local).all() or not np.isfinite(global_frame).all():
        raise ValueError('Observation features must remain finite')
    global_blocks=[]
    offset=0
    for name,value in zip(('all_local_frames','all_desired_gains','all_coupling_gains',
                           'all_pf_averages','previous_powers','remaining_time'),global_parts):
        global_blocks.append(dict(name=name,start=offset,stop=offset+len(value)))
        offset+=len(value)
    metadata=dict(state_mode=mode,top_k=int(top_k),local_dim=int(local.shape[-1]),
                  state_dim=int(global_frame.size),local_feature_names=feature_names,
                  local_feature_blocks=feature_blocks,global_feature_blocks=global_blocks,
                  incoming_cell_ids=np.asarray(incoming_ids,dtype=int).tolist(),
                  outgoing_victim_cell_ids=np.asarray(outgoing_ids,dtype=int).tolist(),
                  normalization='fixed physical scales; no dataset fitting',
                  temporal_semantics='current physical channels and PRE-action PF state; previous measured values are past only',
                  incoming_ranking='mean current coupling times previous interferer power; stable cell-ID ties',
                  outgoing_ranking='mean current coupling to other victim groups; stable cell-ID ties')
    if service is not None:
        metadata.update(service_guard_enabled=True,
            service_ratio_normalization=f'PRE ratios clipped to [0,{ratio_clip:g}] then divided by {ratio_clip:g}; raw ratios retained in info',
            service_reference_time='past independent PF-full service reference supplied by simulator/controller; no future trace samples',
            service_off_streak_normalization=f'past factual consecutive off slots clipped at {streak_scale}, divided by {streak_scale}',
            service_neighbor_information='all six other sector PRE ratios/deficits and previous powers; additional explicit signaling assumption')
        if hysteresis:
            metadata.update(service_recovery_rule='causal PRE service hysteresis; no off-streak clock',
                service_power_bounds='current own physical lower/upper bounds divided by Pmax')
    return local,global_frame,metadata


def _append_joint_candidates(add,system,cell,channel,avg,n_users,rank,
                             gain,previous_sinr,previous_interference,measured):
    candidates=np.asarray(system['candidate_ues'])
    groups=np.asarray(system['candidate_groups'])
    scores=np.asarray(system['candidate_group_scores'],dtype=float)
    single=np.asarray(system['candidate_single_pf'],dtype=float)
    if (candidates.ndim!=2 or candidates.shape[0]!=7 or candidates.shape[1]<rank
            or candidates.dtype.kind not in 'iu' or np.any(candidates<0) or np.any(candidates>=n_users)
            or groups.ndim!=3 or groups.shape[0]!=7 or groups.shape[2]!=rank or groups.shape[1]<1
            or groups.dtype.kind not in 'iu' or np.any(groups<0) or np.any(groups>=n_users)
            or scores.shape!=groups.shape[:2] or single.shape!=candidates.shape
            or not np.isfinite(scores).all() or not np.isfinite(single).all()
            or np.any(scores<0) or np.any(single<0)):
        raise ValueError('Joint candidate UE/group IDs and scores must have consistent finite shapes')
    per_cell=n_users//7
    if (np.any(candidates//per_cell!=np.arange(7)[:,None])
            or np.any(groups//per_cell!=np.arange(7)[:,None,None])):
        raise ValueError('Joint candidate and group UE IDs must belong to their cell')
    ids=candidates[cell]
    if len(np.unique(ids))!=len(ids):
        raise ValueError('Joint candidate UE IDs must be unique within a cell')
    for group in groups[cell]:
        if len(np.unique(group))!=rank or not np.isin(group,ids).all():
            raise ValueError('Each joint group must select rank unique candidate UEs')
    channel_gain=np.sum(np.abs(channel[cell,ids])**2,axis=-1)
    ue_features=np.column_stack((ids/max(n_users-1,1),gain(channel_gain),np.log1p(avg[ids])/3,
        np.log1p(single[cell])/5,previous_sinr(ids),previous_interference(ids),measured[ids]))
    add('candidate_ue_features',ue_features)
    add('candidate_group_global_ue_id',groups[cell]/max(n_users-1,1))
    add('candidate_group_pf_metric',np.log1p(scores[cell])/5)
