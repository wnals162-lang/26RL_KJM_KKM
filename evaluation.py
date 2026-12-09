"""Complete-episode, paired-channel evaluation and explicitly scoped metrics."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from .environment import ResearchEnv
from . import baselines


def window_metrics(raw,cfg,start=0):
    rates=np.asarray(raw['rates_bps'],float)[:,start:]
    powers=np.asarray(raw['powers'],float)[:,start:]
    sinr=np.asarray(raw['sinr'],float)[:,start:]
    if rates.ndim!=3 or not rates.shape[1] or powers.shape[:2]!=rates.shape[:2]:
        raise ValueError('Require complete nonempty episode-by-slot metrics')
    means=rates.mean(1);squares=(means*means).sum(1)
    fairness=np.divide(means.sum(1)**2,means.shape[1]*squares,out=np.zeros(len(means)),where=squares>0)
    sum_rate=float(rates.sum(-1).mean());power=float(powers.sum(-1).mean())
    result=dict(network_mbps=sum_rate/1e6,mean_ue_mbps=float(means.mean()/1e6),
        p05_ue_mbps=float(np.percentile(means,5)/1e6),jain_fairness=float(fairness.mean()),
        worst_episode_p05_ue_mbps=float(np.percentile(means,5,axis=1).min()/1e6),
        absolute_ue_floor_violation_fraction=float((means<float(cfg.get('service_absolute_ue_floor_mbps',3.))*1e6).mean()),
        pf_utility=float(np.log(means/cfg['bandwidth_hz']+cfg['pf_epsilon']).sum(-1).mean()),
        main_mbps=float(rates[...,:cfg['ues_per_cell']].sum(-1).mean()/1e6),
        mean_linear_sinr=float(sinr.mean()),mean_db_sinr=float((10*np.log10(np.maximum(sinr,1e-30))).mean()),
        total_power_w=power,energy_efficiency_mbit_j=sum_rate/power/1e6 if power>0 else 0.,
        objective_mean_raw=float(np.asarray(raw['utility'])[:,start:].mean()),
        normalized_reward_mean=float(np.asarray(raw['rewards'])[:,start:].mean()),
        measured_slots=int(rates.shape[1]),window_start=int(start))
    sectors=rates.reshape(*rates.shape[:2],int(cfg.get('n_bs',7)),int(cfg['ues_per_cell'])).sum(-1)
    for i,value in enumerate(sectors.mean((0,1))/1e6):result[f'sector_{i+1}_mbps']=float(value)
    maximum=float(cfg['p_max_w']);all_p=np.asarray(raw['powers'],float)
    before=np.concatenate((np.full_like(all_p[:,:1],maximum),all_p[:,:-1]),axis=1)
    delta=np.abs(all_p-before)[:,start:]
    result.update(mute_fraction=float(np.isclose(powers,0.).mean()),maximum_power_fraction=float(np.isclose(powers,maximum).mean()),
        intermediate_power_fraction=float((~np.isclose(powers,0.)&~np.isclose(powers,maximum)).mean()),
        maximum_power_step_w=float(delta.max()),power_switch_fraction=float((delta>1e-8).mean()),
        near_off_fraction=float((powers<=.25+1e-10).mean()),near_maximum_fraction=float((powers>=maximum-.25-1e-10).mean()),
        mean_absolute_power_step_w=float(delta.mean()),rms_power_step_w=float(np.sqrt(np.square(delta).mean())),
        meaningful_power_switch_fraction=float((delta>float(cfg.get('service_switch_threshold_w',.25))+1e-10).mean()))
    for i,value in enumerate(np.histogram(powers,bins=np.linspace(0,maximum,41))[0]/powers.size):
        result[f'power_histogram_bin_{i}_fraction']=float(value)
    for i,value in enumerate(cfg['power_levels_w']):result[f'power_level_{i}_fraction']=float(np.isclose(powers,value).mean())
    longest=0
    for sequence in np.isclose(powers,0.).transpose(0,2,1).reshape(-1,powers.shape[1]):
        run=0
        for off in sequence:
            run=run+1 if off else 0;longest=max(longest,run)
    result['longest_off_run_slots']=int(longest)
    if 'reference_rates_bps' in raw:
        reference=np.asarray(raw['reference_rates_bps'],float)[:,start:].mean(1)
        if reference.shape!=means.shape:raise ValueError('Service reference and factual UE windows differ')
        eps=float(cfg['pf_epsilon'])*float(cfg['bandwidth_hz'])
        sector_means=means.reshape(len(means),7,int(cfg['ues_per_cell'])).sum(-1)
        sector_reference=reference.reshape(sector_means.shape[0],7,int(cfg['ues_per_cell'])).sum(-1)
        ratios=sector_means/np.maximum(sector_reference,eps)
        sf=float(cfg.get('service_sector_target_fraction',.9));uf=float(cfg.get('service_ue_target_fraction',.8))
        result.update(worst_episode_sector_ratio=float(ratios.min()),mean_sector_ratio=float(ratios.mean()),
            sector_target_violation_fraction=float((sector_means+eps<sf*sector_reference).mean()),
            ue_target_violation_fraction=float((means+eps<uf*reference).mean()),
            service_sector_target_fraction=sf,service_ue_target_fraction=uf)
        for i,value in enumerate(ratios.mean(0)):result[f'sector_{i+1}_reference_ratio']=float(value)
    return result


def evaluate(cfg,episodes,*,policy=None,baseline=None,seed=0,prefix=None,
             service_reference_root=None,service_metrics_config=None):
    episodes=list(episodes)
    if not episodes or (policy is None)==(baseline is None):raise ValueError('Require episodes and exactly one policy/baseline')
    run_cfg=dict(cfg);method=baseline
    if baseline in ('rr_full','pf_full','pf_random'):
        run_cfg.update(scheduler='round_robin' if baseline=='rr_full' else 'greedy',joint_scheduling=False)
        method='random' if baseline=='pf_random' else 'maximum'
    raw={k:[] for k in ('rates_bps','powers','sinr','selected','utility','rewards','guard_satisfied','recovery_active')}
    decisions=[];environment_times=[];context=[];episode_ids=[];channel_seeds=[];reference_rates=[]
    metric_cfg=dict(cfg)
    if service_metrics_config is not None:
        metric_cfg.update({k:v for k,v in service_metrics_config.items() if k.startswith('service_')})
    reference_root=service_reference_root or cfg.get('service_reference_root')
    for episode in episodes:
        if reference_root is not None or cfg.get('service_guard_enabled',False):
            from umi.service_reference import load_reference
            reference_rates.append(load_reference(cfg,episode,reference_root)*cfg['bandwidth_hz'])
        env=ResearchEnv(run_cfg,episode,service_reference_root=reference_root)
        obs,_=env.reset(seed=int(episode['seed']))
        if policy is not None and hasattr(policy,'reset'):policy.reset()
        rng=np.random.default_rng(int(episode['seed'])+int(seed))
        trajectory={k:[] for k in raw}
        while True:
            t=time.perf_counter()
            if policy is None:action,continuous,meta=baselines.choose(env,method,rng)
            else:action,continuous,meta=policy(obs),bool(getattr(policy,'is_continuous',False)),dict(csi='global_current' if str(getattr(policy,'algorithm','')).startswith('central_') else 'local_top_k')
            decisions.append(time.perf_counter()-t);context.append(meta)
            t=time.perf_counter()
            obs,reward,terminated,truncated,info=(env.step_powers(action) if continuous else env.step(action))
            environment_times.append(time.perf_counter()-t)
            if truncated:raise ValueError('Evaluation must cover the full physical episode')
            trajectory['rates_bps'].append(info['actual_se']*run_cfg['bandwidth_hz'])
            trajectory['powers'].append(info['powers']);trajectory['sinr'].append(info['sinr'])
            trajectory['selected'].append(info['selected']);trajectory['utility'].append(info['utility'])
            trajectory['rewards'].append(reward)
            trajectory['guard_satisfied'].append(bool(info.get('actuator_guard_satisfied',True)))
            trajectory['recovery_active'].append(np.asarray(info.get('recovery_active_pre',np.zeros(7,bool)),bool))
            if terminated:break
        for k in raw:raw[k].append(np.asarray(trajectory[k]))
        episode_ids.append(str(episode['episode_id']));channel_seeds.append(int(episode['seed']))
        env.close()
    raw={k:np.stack(v) for k,v in raw.items()}
    if reference_rates:raw['reference_rates_bps']=np.stack(reference_rates)
    warmup=int(cfg.get('evaluation_warmup_slots',300))
    if not 0<=warmup<raw['rates_bps'].shape[1]:raise ValueError('Evaluation warmup must leave measured slots')
    full=window_metrics(raw,metric_cfg,0);summary=window_metrics(raw,metric_cfg,warmup)
    summary.update({'full_'+k:v for k,v in full.items()})
    summary.update(episodes=len(episodes),episode_ids=episode_ids,channel_seeds=channel_seeds,
        inference_ms=float(np.mean(decisions)*1000),environment_ms=float(np.mean(environment_times)*1000),
        reward_name=cfg['reward_name'],reward_scale=float(cfg['reward_scale']),method=baseline or 'rl',
        objective='mean(raw per-agent reward); different reward families are separate objectives',
        csi_access=context[-1].get('csi',context[-1].get('scope','full_current_for_optimizer')),
        oracle=bool(context[-1].get('oracle',False)),
        action_scope=('fixed_PF_group_continuous_power' if continuous else
                      'joint_UE_group_power' if run_cfg.get('joint_scheduling') else 'fixed_PF_group_power'),
        power_levels_w=list(run_cfg['power_levels_w']),n_power_levels=len(run_cfg['power_levels_w']),
        power_domain={'continuous':[0.,float(run_cfg['p_max_w'])]} if continuous else {'discrete':list(run_cfg['power_levels_w'])},
        criterion_scope='post-warmup complete episode bank; no individual-slot guarantee')
    summary.update(actuator_guard_enabled=bool(run_cfg.get('actuator_guard_enabled',False)),
        service_reference_scope='independent all-10W greedy-PF, same episode and measurement window' if reference_rates else 'not evaluated',
        service_target_scope='fractions are research targets, not guaranteed per-UE or per-slot QoS')
    summary.update(power_policy=run_cfg.get('power_policy','discrete'),
        primaldual_learning=bool(run_cfg.get('primaldual_learning',False)),
        learning_objective='normalized base PF reward minus frozen-per-rollout dual-weighted costs' if run_cfg.get('primaldual_learning',False) else 'declared environment reward',
        evaluation_dual_adaptation=False)
    if policy is not None and run_cfg.get('service_guard_enabled',False):
        summary['csi_access']='local_top_k_plus_delayed_service_reference'
    if run_cfg.get('actuator_guard_enabled',False):
        rule=run_cfg.get('recovery_rule','fixed_off_cap')
        summary['action_scope']+=f"_slew{run_cfg.get('max_power_step_w',2.5):g}_"+(rule if rule=='service_hysteresis' else f"off{int(run_cfg.get('max_off_slots',2))}")
        summary['actuator_guard_satisfied']=bool(raw['guard_satisfied'].all() and full['maximum_power_step_w']<=float(run_cfg.get('max_power_step_w',2.5))+1e-8)
        summary['recovery_active_fraction']=float(raw['recovery_active'][:,warmup:].mean())
    if continuous:
        summary['n_power_levels']=None
        summary['power_levels_w']=None
        summary['continuous_policy_evaluation']='deterministic distribution mean' if policy is not None else context[-1].get('note','continuous optimizer')
        if policy is not None and run_cfg.get('power_policy')=='hybrid_beta':
            summary.update(action_scope='fixed_PF_group_hybrid_OFF_continuous_ON_power',
                power_domain={'point_mass':[0.],'continuous_ON':[0.,float(run_cfg['p_max_w'])],
                    'endpoint_semantics':'OFF is an exact zero atom; ON uses the interior of its causal power bounds'},
                actor_head_outputs=3,
                continuous_policy_evaluation='deterministic Bernoulli gate plus conditional ON Beta mean',
                hybrid_policy_evaluation='gate selects exact OFF or continuous ON; never mean across OFF and ON')
        if policy is None and context[-1].get('quantized_benchmark'):
            summary.update(quantized_benchmark=True,search_grid_w=context[-1]['search_grid_w'],
                action_scope='fixed_PF_group_continuous_bounds_coordinate_grid_search',
                continuous_policy_evaluation=context[-1]['note'])
    if not continuous:
        import hashlib
        grid=hashlib.sha256(json.dumps(list(run_cfg['power_levels_w'])).encode()).hexdigest()[:6]
        summary['action_scope']+=f"_grid{len(run_cfg['power_levels_w'])}_{grid}"
    raw['episode_ids']=np.asarray(episode_ids);raw['episode_seeds']=np.asarray(channel_seeds)
    raw['ue_mean_mbps']=raw['rates_bps'][:,warmup:].mean(1)/1e6
    raw['sector_mean_mbps']=raw['ue_mean_mbps'].reshape(len(episodes),7,int(cfg['ues_per_cell'])).sum(-1)
    if reference_rates:
        ref=raw['reference_rates_bps'][:,warmup:].mean(1)/1e6
        eps=cfg['pf_epsilon']*cfg['bandwidth_hz']/1e6
        raw['reference_ue_mean_mbps']=ref
        raw['ue_reference_ratio']=raw['ue_mean_mbps']/np.maximum(ref,eps)
        raw['sector_reference_ratio']=raw['sector_mean_mbps']/np.maximum(ref.reshape(len(episodes),7,int(cfg['ues_per_cell'])).sum(-1),eps)
    if prefix is not None:
        prefix=Path(prefix);prefix.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(str(prefix)+'.npz',**raw)
        from umi.json_io import atomic_json_save
        atomic_json_save(str(prefix)+'.json',dict(artifact_stage='trajectory_only',summary=summary,config=run_cfg))
    return summary,raw
