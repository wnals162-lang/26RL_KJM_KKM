"""Seven-sector decentralized interface over normalized PF/ZF PHY kernels.

Each BS transmits one *total cell power*, divided equally among its selected
rank streams by the legacy normalized-ZF effective gains. Joint scheduling
chooses a current causal UE group and its total power; it never changes the
exogenous channel trace. All reward queries are hypothetical and side-effect
free, including their PF-average updates and mute-one-cell counterfactuals.
"""
from __future__ import annotations

from collections import deque
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np

from simulation_core.configuration import load_config
from simulation_core.environment.cellular_env import CellularEnv
from simulation_core.environment.effective_channel import compute_effective_gains
from simulation_core.environment.pf_scheduler import estimate_interference,group_pf_scores
from simulation_core.environment.sinr import rates_from_gains

from .rewards import REWARD_NAMES,compute_rewards


def _positive_integer(value,name):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


class ResearchEnv:
    """Joint seven-agent power control, with optional causal UE-group actions."""
    n_agents=7

    def __init__(self,config=None,episode=None,*,service_reference_root=None):
        self.config=load_config(**dict(config or {}))
        self._service_reference_root=service_reference_root
        if str(self.config.get('scenario','')).startswith('UMi'):
            if episode is None:
                raise ValueError('UMi requires an explicitly generated UMi episode; old Rayleigh fallback is disabled')
            physical=('scenario','channel_model','n_antennas','ues_per_cell','site_isd_m','carrier_hz',
                      'array_rows','array_cols','antenna_spacing_lambda','downtilt_deg')
            if any(episode['config'].get(k)!=self.config.get(k) for k in physical):
                raise ValueError('UMi episode physical settings differ from the requested model')
        if self.config.get('rate_protection') or self.config.get('fixed_maximum_warmup'):
            raise ValueError('ResearchEnv uses rate_protection=False and fixed_maximum_warmup=False')
        controlled=self.config.get('controlled_bs')
        if controlled is not None and list(controlled)!=list(range(7)):
            raise ValueError('ResearchEnv has seven BS agents; controlled_bs must cover all seven cells')
        if self.config.get('joint_action_profiles') is not None:
            raise ValueError('ResearchEnv uses per-cell powers/groups, not legacy joint profile banks')
        self.reward_name=self.config.get('reward_name',self.config.get('research_reward',self.config.get('reward','local_sum_rate')))
        if self.reward_name not in REWARD_NAMES:
            raise ValueError(f'Unknown research reward: {self.reward_name!r}')
        self.config['reward_name']=self.reward_name
        for flag in ('service_guard_enabled','actuator_guard_enabled'):
            if not isinstance(self.config.get(flag,False),bool):raise ValueError(flag+' must be boolean')
        self.service_guard_enabled=bool(self.config.get('service_guard_enabled',False))
        self.actuator_guard_enabled=bool(self.config.get('actuator_guard_enabled',False))
        self.recovery_rule=self.config.get('recovery_rule','off_streak')
        if self.recovery_rule not in ('off_streak','service_hysteresis'):
            raise ValueError('recovery_rule must be off_streak or service_hysteresis')
        self.power_policy=self.config.get('power_policy','discrete')
        if self.power_policy not in ('discrete','continuous_beta','hybrid_beta'):
            raise ValueError('power_policy must be discrete, continuous_beta or hybrid_beta')
        if self.recovery_rule=='service_hysteresis' and not self.service_guard_enabled:
            raise ValueError('Service hysteresis requires an independent service reference')
        if self.reward_name in ('service_guarded_pf','service_constrained_pf') and not self.service_guard_enabled:
            raise ValueError('Service reward requires service_guard_enabled and an independent reference')
        self.reward_scale=float(self.config.get('reward_scale',1.))
        if not np.isfinite(self.reward_scale) or self.reward_scale<=0:
            raise ValueError('reward_scale must be finite and positive, fitted on TRAIN before evaluation')
        self.config['reward_scale']=self.reward_scale
        self.state_mode=self.config.get('state_mode','base')
        if self.state_mode not in ('base','enriched'):
            raise ValueError('state_mode must be base or enriched')
        top_k=self.config.get('top_k',2)
        if isinstance(top_k,bool) or not isinstance(top_k,Integral) or not 0<=top_k<7:
            raise ValueError('top_k must be an integer in [0,6]')
        self.config['top_k']=int(top_k)
        self.config['state_mode']=self.state_mode
        self.history=_positive_integer(self.config.get('observation_history',1),'observation_history')
        self.joint_scheduling=self.config.get('joint_scheduling',False)
        if not isinstance(self.joint_scheduling,bool):
            raise ValueError('joint_scheduling must be boolean')
        self.config['joint_scheduling']=self.joint_scheduling
        if self.joint_scheduling and self.power_policy in ('continuous_beta','hybrid_beta'):
            raise ValueError('Continuous power policy supports fixed PF groups only')
        self.scheduler=self.config.get('scheduler','greedy')
        if self.scheduler not in ('greedy','round_robin','topk_pf'):
            raise ValueError('scheduler must be greedy, round_robin or topk_pf')
        self.config['scheduler']=self.scheduler
        self.rank=int(self.config['rank'])
        self.power_levels=np.asarray(self.config['power_levels_w'],dtype=np.float64)
        if not np.isfinite(self.power_levels).all():
            raise ValueError('Power levels must be finite physical total-cell watts')
        self.n_power_levels=len(self.power_levels)
        requested=self.config.get('candidate_ues',self.config.get('candidate_ue_count',self.config.get('candidate_ues_per_cell',6)))
        requested=_positive_integer(requested,'candidate_ues')
        self.config['candidate_ues']=requested
        self.candidate_ue_count=min(requested,int(self.config['ues_per_cell']))
        if self.joint_scheduling and self.candidate_ue_count<self.rank:
            raise ValueError('Joint scheduling candidate_ues must be at least rank')
        self.n_groups=comb(self.candidate_ue_count,self.rank) if self.joint_scheduling else 1
        if self.n_groups>_positive_integer(self.config.get('max_joint_groups',10000),'max_joint_groups'):
            raise ValueError('Too many joint UE groups; lower candidate_ues')
        self.n_actions=self.n_groups*self.n_power_levels
        base_config=dict(self.config,rate_protection=False,fixed_maximum_warmup=False,
                         observe_protection_budget=False,controlled_bs=None,
                         # Power-mode stepping does not use a central action
                         # table. Avoid constructing 6**7 unused combinations.
                         joint_action_profiles=[[float(self.config['p_max_w'])]*7],
                         observation_history=1,observe_remaining_time=False,observe_selected_ue_ids=False)
        self.base=CellularEnv(base_config,episode=episode,model='C',action_mode='power',scheduler=self.scheduler)
        self.core=self.base
        self.episode=episode
        self.local_dim=0
        self.state_dim=0
        self.local_frame_dim=0
        self.state_frame_dim=0
        self.action_semantics=dict(
            representation='UE_group_and_total_cell_power' if self.joint_scheduling else 'total_cell_power',
            n_agents=7,n_actions=self.n_actions,power_levels_w=self.power_levels.tolist(),
            index_order='group-major; power-index varies fastest' if self.joint_scheduling else 'power_levels_w order',
            candidate_ues=self.candidate_ue_count if self.joint_scheduling else None,
            n_groups=self.n_groups,streams_per_cell=self.rank,
            stream_power='total cell power divided equally by rank; gain already includes 1/rank',
            groups='lexicographic combinations of sorted current Top-PF candidate global UE IDs' if self.joint_scheduling else 'pre-action synchronous scheduler',
            counterfactual='mute one cell with current groups and beams frozen',
            channel_trace='exogenous; actions affect PF history and later scheduling only')
        self._local_frames=deque(maxlen=self.history)
        self._global_frames=deque(maxlen=self.history)
        self._last_observation_slot=None
        self.observation=None
        self.off_streak=np.zeros(7,dtype=np.int64)
        self.recovery_active=np.zeros(7,dtype=bool)
        self.reference_avg_se=None
        self._service_reference_se=None

    @property
    def slot(self): return self.base.slot

    @property
    def n_slots(self): return self.base.n_slots

    @property
    def done(self): return self.base.done

    @property
    def trace(self): return self.base.trace

    @property
    def avg_se(self): return self.base.avg_se

    @property
    def selected(self): return self.base.selected

    def reset(self,seed=None):
        _,info=self.base.reset(seed=seed)
        n_ue=len(self.base.avg_se)
        self.off_streak=np.zeros(7,dtype=np.int64)
        self.recovery_active=np.zeros(7,dtype=bool)
        if self.service_guard_enabled:
            reference=self.config.get('service_reference_se')
            if reference is None:reference=self.trace.get('service_reference_se')
            if reference is None:
                from umi.service_reference import load_reference
                reference=load_reference(self.config,self.trace,self._service_reference_root or self.config.get('service_reference_root'))
            reference=np.asarray(reference,dtype=np.float64)
            if reference.shape!=(self.n_slots,n_ue) or not np.isfinite(reference).all() or np.any(reference<0):
                raise ValueError('Independent service reference must be finite nonnegative actual SE with shape (T,all_UEs)')
            self._service_reference_se=reference.copy()
            self._service_reference_se.setflags(write=False)
            self.reference_avg_se=np.full(n_ue,float(self.config['pf_initial_se']))
            if self.recovery_rule=='service_hysteresis':
                from .service import service_recovery_state
                self.recovery_active=np.asarray(service_recovery_state(
                    self.base.avg_se,self.reference_avg_se,self.recovery_active,self.config),dtype=bool)
        else:
            self.reference_avg_se=None
            self._service_reference_se=None
        self._previous=dict(sinr=np.zeros(n_ue),interference_w=np.zeros(n_ue),
                            measured=np.zeros(n_ue),per_cell_se=np.zeros(7))
        self._local_frames.clear()
        self._global_frames.clear()
        self._last_observation_slot=None
        self._refresh_observation()
        info.update(self._research_info())
        return self._copy_observation(),info

    def _reference_next(self):
        if not self.service_guard_enabled:return None
        alpha=float(self.config['pf_alpha'])
        return (1-alpha)*self.reference_avg_se+alpha*self._service_reference_se[self.slot]

    def _power_action_mask(self):
        if not self.actuator_guard_enabled:return np.ones((7,self.n_power_levels),dtype=bool)
        from .service import allowed_power_mask
        kwargs={'recovery_active':self.recovery_active} if self.recovery_rule=='service_hysteresis' else {}
        mask=np.asarray(allowed_power_mask(self.base.previous_powers,self.off_streak,self.config,**kwargs),dtype=bool)
        if mask.shape!=(7,self.n_power_levels) or not mask.any(axis=-1).all():
            raise ValueError('Actuator guard must leave at least one legal power for every sector')
        return mask

    def action_mask(self):
        """Current legal action indices; group-major power-last for joint mode."""
        return np.tile(self._power_action_mask(),(1,self.n_groups))

    def _continuous_guard_satisfied(self,powers):
        if not self.actuator_guard_enabled:return True
        if self.recovery_rule=='service_hysteresis':
            bounds=self.power_bounds()
            return bool(np.all(powers>=bounds[:,0]-1e-12) and np.all(powers<=bounds[:,1]+1e-12))
        step=float(self.config.get('max_power_step_w',2.5))
        max_off=int(self.config.get('max_off_slots',2))
        return bool(np.all(np.abs(powers-self.base.previous_powers)<=step+1e-12)
                    and np.all((powers>0)|(self.off_streak<max_off)))

    def power_bounds(self):
        """Current causal physical bounds; continuous execution is never rounded."""
        if not self.actuator_guard_enabled:
            return np.column_stack((np.zeros(7),np.full(7,float(self.config['p_max_w']))))
        if self.recovery_rule=='service_hysteresis':
            from .service import actuator_bounds
            bounds=np.asarray(actuator_bounds(self.base.previous_powers,self.recovery_active,self.config),float)
        else:
            step=float(self.config.get('max_power_step_w',2.5));previous=self.base.previous_powers
            bounds=np.column_stack((np.maximum(0.,previous-step),np.minimum(float(self.config['p_max_w']),previous+step)))
        if bounds.shape!=(7,2) or not np.isfinite(bounds).all() or np.any(bounds[:,1]<=bounds[:,0]):
            raise ValueError('Continuous power bounds must be finite positive-width seven-sector intervals')
        return bounds.copy()

    def _research_info(self):
        info=dict(reward_name=self.reward_name,reward_scale=self.reward_scale,
                  joint_scheduling=self.joint_scheduling,action_semantics=dict(self.action_semantics),
                  weights_pre=1/(self.base.avg_se.copy()+float(self.config['pf_epsilon'])),
                  avg_pre=self.base.avg_se.copy())
        if self.joint_scheduling:
            info.update(candidate_ues=self.candidate_ues.copy(),candidate_groups=self.candidate_groups.copy(),
                        candidate_pf_scores=self.candidate_group_scores.copy())
        if self.service_guard_enabled:
            from .service import service_statistics
            stats=service_statistics(self.base.avg_se,self.reference_avg_se,self.config)
            info.update(service_reference_avg_pre=self.reference_avg_se.copy(),
                        service_sector_ratios=stats['sector_ratios'].copy(),
                        service_ue_ratios=stats['ue_ratios'].copy())
        if self.service_guard_enabled or self.actuator_guard_enabled:
            info.update(off_streak=self.off_streak.copy(),actuator_guard_enabled=self.actuator_guard_enabled)
        if self.recovery_rule=='service_hysteresis':
            info.update(recovery_active=self.recovery_active.copy(),power_bounds=self.power_bounds(),
                recovery_rule=self.recovery_rule)
        return info

    def _prepare_candidates(self):
        if not self.joint_scheduling:
            return
        base=self.base
        serving=np.repeat(np.arange(7),int(self.config['ues_per_cell']))
        interference=estimate_interference(base.H,serving,base.previous_powers,base.previous_precoders)
        c,g,r=self.candidate_ue_count,self.n_groups,self.rank
        self.candidate_ues=np.empty((7,c),dtype=np.int64)
        self.candidate_single_pf=np.empty((7,c),dtype=float)
        self.candidate_groups=np.empty((7,g,r),dtype=np.int64)
        self.candidate_group_scores=np.empty((7,g),dtype=float)
        self._candidate_beams=np.empty((7,g,int(self.config['n_antennas']),r),dtype=np.complex128)
        per_cell=int(self.config['ues_per_cell'])
        reference=float(self.config.get('reference_power_w',self.config['p_max_w']))
        for cell in range(7):
            users=np.arange(cell*per_cell,(cell+1)*per_cell)
            single,_=group_pf_scores(base.H[cell],users[:,None],base.avg_se,interference,
                reference,base.noise_w,float(self.config['pf_epsilon']))
            candidate=np.sort(users[np.argsort(-single,kind='stable')[:c]])
            groups=np.asarray(list(combinations(candidate.tolist(),r)),dtype=np.int64)
            scores,beams=group_pf_scores(base.H[cell],groups,base.avg_se,interference,
                reference,base.noise_w,float(self.config['pf_epsilon']))
            self.candidate_ues[cell]=candidate
            self.candidate_single_pf[cell]=single[candidate-cell*per_cell]
            self.candidate_groups[cell]=groups
            self.candidate_group_scores[cell]=scores
            self._candidate_beams[cell]=beams

    def _current_system(self):
        base=self.base
        system=dict(desired=base.desired,coupling=base.coupling,owners=base.owners,
            selected=base.selected,avg_pre=base.avg_se,
            weights=1/(base.avg_se+float(self.config['pf_epsilon'])),
            previous_powers=base.previous_powers,noise_w=base.noise_w,
            p_max_w=float(self.config['p_max_w']),
            reference_power_w=float(self.config.get('reference_power_w',self.config['p_max_w'])),
            H=base.H,slot=base.slot,n_slots=base.n_slots)
        if self.service_guard_enabled:
            system.update(reference_avg_pre=self.reference_avg_se,off_streak=self.off_streak,
                          power_action_mask=self._power_action_mask())
            if self.recovery_rule=='service_hysteresis':
                system.update(recovery_active=self.recovery_active.copy(),power_bounds=self.power_bounds())
        return system

    def _refresh_observation(self):
        from .observations import build_features
        self._prepare_candidates()
        system=self._current_system()
        if self.joint_scheduling:
            system.update(candidate_ues=self.candidate_ues,candidate_single_pf=self.candidate_single_pf,
                          candidate_groups=self.candidate_groups,candidate_group_scores=self.candidate_group_scores)
        local,global_state,metadata=build_features(system,self.config,self._previous)
        self.local_frame_dim=local.shape[1]
        self.state_frame_dim=len(global_state)
        if not self._local_frames:
            self._local_frames.extend(local.copy() for _ in range(self.history))
            self._global_frames.extend(global_state.copy() for _ in range(self.history))
        elif self._last_observation_slot==self.slot:
            self._local_frames[-1]=local.copy()
            self._global_frames[-1]=global_state.copy()
        else:
            self._local_frames.append(local.copy())
            self._global_frames.append(global_state.copy())
        self._last_observation_slot=self.slot
        local=np.concatenate(tuple(self._local_frames),axis=1).astype(np.float32)
        global_state=np.concatenate(tuple(self._global_frames)).astype(np.float32)
        self.local_dim=local.shape[1]
        self.state_dim=len(global_state)
        self.observation_metadata=dict(metadata,history=self.history,
            history_order='oldest frame first per-agent; initial frame repeated at reset',
            local_frame_dim=self.local_frame_dim,state_frame_dim=self.state_frame_dim,
            local_dim=self.local_dim,state_dim=self.state_dim)
        self.observation={'local':local,'global':global_state,
                          'action_mask':self.action_mask()}
        if self.power_policy in ('continuous_beta','hybrid_beta'):
            self.observation['power_bounds']=self.power_bounds()
        if self.joint_scheduling:
            self.observation.update(candidate_ues=self.candidate_ues.copy(),candidate_groups=self.candidate_groups.copy(),
                                    candidate_pf_scores=self.candidate_group_scores.astype(np.float32))

    def _copy_observation(self):
        return {key:value.copy() for key,value in self.observation.items()}

    def frozen_system(self):
        if self.joint_scheduling:
            raise ValueError('frozen_system requires static pre-action groups; joint scheduling must use evaluate_actions')
        if self.base.done:
            raise RuntimeError('reset is required before querying a prepared physical state')
        base=self.base
        all_weights=1/(base.avg_se+float(self.config['pf_epsilon']))
        return dict(desired=base.desired.copy(),coupling=base.coupling.copy(),owners=base.owners.copy(),
                    noise_w=float(base.noise_w),p_max_w=float(self.config['p_max_w']),
                    selected=base.selected.copy(),avg_pre=base.avg_se.copy(),
                    weights=all_weights[base.selected.ravel()].copy(),weights_all=all_weights.copy(),
                    previous_powers=base.previous_powers.copy(),precoders=base.W.copy(),
                    bandwidth_hz=float(self.config['bandwidth_hz']),rank=self.rank,
                    selected_ue_ids=base.selected.copy(),channel_slot=base.slot,
                    power_convention='total cell watts; effective desired/coupling already include 1/rank',
                    reward_name=self.reward_name,utility='mean raw per-agent reward')

    def _powers(self,powers):
        p=np.atleast_2d(np.asarray(powers,dtype=float))
        if (p.ndim!=2 or p.shape[1]!=7 or not len(p) or not np.isfinite(p).all()
                or np.any(p<0) or np.any(p>self.config['p_max_w'])):
            raise ValueError('Powers must be a nonempty candidate-by-seven matrix in [0,Pmax]')
        return p

    def _actions(self,actions):
        a=np.asarray(actions)
        if a.ndim==1:
            a=a[None,:]
        if (a.ndim!=2 or a.shape[1]!=7 or not len(a) or a.dtype.kind not in 'iu'
                or np.any(a<0) or np.any(a>=self.n_actions)):
            raise ValueError('Actions must contain seven integer indices per candidate in [0,n_actions)')
        return a.astype(np.int64,copy=False)

    def _groups_for_action(self,actions):
        groups=actions//self.n_power_levels
        selected=np.stack([self.candidate_groups[cell,groups[cell]] for cell in range(7)])
        beams=np.stack([self._candidate_beams[cell,groups[cell]] for cell in range(7)])
        desired,coupling=compute_effective_gains(self.base.H,selected,beams)
        return selected,beams,desired,coupling

    def _evaluate_system(self,p,selected,desired,coupling):
        base=self.base
        pre=base.avg_se.copy()
        owners=np.repeat(np.arange(7),self.rank)
        sinr,rates=rates_from_gains(desired,coupling,p,owners,base.noise_w,float(self.config['bandwidth_hz']))
        stream=rates/float(self.config['bandwidth_hz'])
        actual=np.zeros((len(p),len(pre)))
        actual[:,selected.ravel()]=stream
        following=(1-float(self.config['pf_alpha']))*pre+float(self.config['pf_alpha'])*actual
        details=dict(sinr=sinr,rates_bps=rates,stream_se=stream,actual_se=actual,next_avg=following,
                     per_cell_se=stream.reshape(len(p),7,self.rank).sum(axis=-1),powers=p.copy(),
                     selected=np.broadcast_to(selected,(len(p),)+selected.shape).copy())
        context={}
        if self.service_guard_enabled:
            reference_next=self._reference_next()
            context=dict(reference_next=reference_next,previous_powers=base.previous_powers.copy())
            details['reference_next_avg']=np.broadcast_to(reference_next,(len(p),len(pre))).copy()
        details.update(compute_rewards(details,p,self.config,1/(pre+float(self.config['pf_epsilon'])),
                                       pre,selected,coupling,owners,base.noise_w,desired,**context))
        if self.service_guard_enabled and self.recovery_rule=='service_hysteresis':
            from .service import constraint_costs
            details['constraint_costs']=np.asarray(constraint_costs(following,reference_next,self.config),float)
        return details

    def evaluate_powers(self,powers,return_details=True):
        """Pure continuous total-power scoring on current frozen scheduled groups."""
        if self.joint_scheduling:
            raise ValueError('Joint scheduling requires evaluate_actions; continuous frozen-group oracle is unsupported')
        if self.base.done:
            raise RuntimeError('reset is required before hypothetical scoring')
        p=self._powers(powers)
        return self._evaluate_system(p,self.base.selected,self.base.desired,self.base.coupling)

    def evaluate_actions(self,actions,return_details=True):
        """Pure batched discrete scoring; joint candidates each recompute gains."""
        if self.base.done:
            raise RuntimeError('reset is required before hypothetical scoring')
        a=self._actions(actions)
        p=self.power_levels[a%self.n_power_levels]
        if not self.joint_scheduling:
            return self._evaluate_system(p,self.base.selected,self.base.desired,self.base.coupling)
        rows=[]
        for indices,powers in zip(a,p):
            selected,_,desired,coupling=self._groups_for_action(indices)
            rows.append(self._evaluate_system(powers[None,:],selected,desired,coupling))
        return {key:(np.concatenate([row[key] for row in rows],axis=0)
                     if isinstance(value,np.ndarray) else value)
                for key,value in rows[0].items()}

    def step(self,actions):
        a=np.asarray(actions)
        if a.shape!=(7,):
            raise ValueError('step requires exactly one seven-agent integer action vector')
        indices=self._actions(a)[0]
        if self.actuator_guard_enabled and not self.action_mask()[np.arange(7),indices].all():
            raise ValueError('Discrete action violates the current actuator power-step/off-streak mask')
        powers=self.power_levels[indices%self.n_power_levels]
        selected_system=self._groups_for_action(indices) if self.joint_scheduling else None
        return self._transition(powers,selected_system)

    def step_powers(self,powers):
        """Execute physical powers, enforcing actuator bounds when configured.

        Continuous oracles use a separately declared unconstrained environment;
        this entry point cannot bypass a guarded environment's actuator rules.
        Pure evaluate_powers remains unrestricted for counterfactual scoring.
        """
        if self.joint_scheduling:
            raise ValueError('step_powers continuous oracle supports static groups only')
        p=np.asarray(powers,dtype=float)
        if p.shape!=(7,):
            raise ValueError('step_powers requires one seven-cell physical power vector')
        p=self._powers(p)[0]
        if self.actuator_guard_enabled and not self._continuous_guard_satisfied(p):
            raise ValueError('Physical power transition violates actuator power-step/off-streak constraints')
        return self._transition(p,None)

    def _transition(self,powers,selected_system):
        if self.base.done:
            raise RuntimeError('reset is required after termination')
        base=self.base
        pre=base.avg_se.copy()
        reference_pre=None if not self.service_guard_enabled else self.reference_avg_se.copy()
        reference_next=self._reference_next()
        old_off_streak=self.off_streak.copy()
        recovery_pre=self.recovery_active.copy()
        bounds_pre=self.power_bounds() if self.recovery_rule=='service_hysteresis' else None
        actuator_satisfied=self._continuous_guard_satisfied(powers)
        if selected_system is None:
            selected,beams,desired,coupling=base.selected,base.W,base.desired,base.coupling
        else:
            selected,beams,desired,coupling=selected_system
        details=self._evaluate_system(powers[None,:],selected,desired,coupling)
        base.selected=selected.copy()
        base.W=beams.copy()
        base.desired=desired.copy()
        base.coupling=coupling.copy()
        _,_,terminated,truncated,info=base.step(powers)
        self.off_streak=np.where(powers<=0,old_off_streak+1,0).astype(np.int64)
        if self.service_guard_enabled:self.reference_avg_se=reference_next.copy()
        if self.recovery_rule=='service_hysteresis':
            from .service import service_recovery_state
            self.recovery_active=np.asarray(service_recovery_state(
                base.avg_se,self.reference_avg_se,self.recovery_active,self.config),dtype=bool)
        # Persist measured values by global UE identity for exactly the previous
        # physical slot. Unsampled UE measurements are explicitly masked out.
        self._previous=dict(sinr=np.zeros(len(pre)),interference_w=np.zeros(len(pre)),
                            measured=np.zeros(len(pre)),per_cell_se=info['per_cell_se'].copy())
        chosen=selected.ravel()
        self._previous['sinr'][chosen]=info['sinr']
        self._previous['interference_w'][chosen]=info['interference_w']
        self._previous['measured'][chosen]=1.
        info.update(raw_rewards=details['raw_rewards'][0].copy(),rewards=details['rewards'][0].copy(),
                    central_reward=float(details['central_reward'][0]),utility=float(details['utility'][0]),
                    pf_state_utility=float(np.log(base.avg_se+float(self.config['pf_epsilon'])).sum()),
                    reward_metadata=details['reward_metadata'],reward_name=self.reward_name,
                    reward_scale=self.reward_scale,avg_pre=pre,
                    weights_pre=1/(pre+float(self.config['pf_epsilon'])),
                    joint_scheduling=self.joint_scheduling,total_transmit_power_w=float(powers.sum()),
                    stream_power_w=np.repeat((powers/self.rank)[:,None],self.rank,axis=1),
                    precoders=beams.copy(),desired=desired.copy(),coupling=coupling.copy())
        for key,value in details.items():
            if key.startswith('service_') and isinstance(value,np.ndarray) and value.shape[:1]==(1,):
                actual=value[0]
                info[key]=float(actual) if np.ndim(actual)==0 else actual.copy()
        if 'constraint_costs' in details:info['constraint_costs']=details['constraint_costs'][0].copy()
        if self.service_guard_enabled:
            from .service import service_statistics
            stats=service_statistics(base.avg_se,self.reference_avg_se,self.config)
            info.update(service_reference_avg_pre=reference_pre,service_reference_avg_next=self.reference_avg_se.copy(),
                service_sector_ratios=stats['sector_ratios'].copy(),service_ue_ratios=stats['ue_ratios'].copy(),
                service_sector_deficits=stats['sector_deficits'].copy(),service_ue_deficits=stats['ue_deficits'].copy())
        if self.service_guard_enabled or self.actuator_guard_enabled:
            info.update(off_streak=self.off_streak.copy(),actuator_guard_enabled=self.actuator_guard_enabled,
                        actuator_guard_satisfied=actuator_satisfied)
        if self.recovery_rule=='service_hysteresis':
            info.update(recovery_active_pre=recovery_pre,recovery_active_next=self.recovery_active.copy(),
                power_bounds_pre=bounds_pre,recovery_rule=self.recovery_rule)
        if not np.allclose(base.avg_se,details['next_avg'][0],rtol=1e-12,atol=1e-14):
            raise AssertionError('Executed legacy PF update differs from pure research scoring')
        if terminated:
            self.observation={key:(np.ones_like(value) if key=='action_mask' else np.zeros_like(value))
                              for key,value in self.observation.items()}
            if self.power_policy in ('continuous_beta','hybrid_beta'):
                # No subsequent action is executed, but the terminal schema
                # remains a valid bounded distribution input for validators.
                self.observation['power_bounds']=self.power_bounds()
        else:
            self._refresh_observation()
        return self._copy_observation(),details['rewards'][0].copy(),terminated,truncated,info

    def close(self):
        if hasattr(self.base,'trace'):
            self.base.close()
