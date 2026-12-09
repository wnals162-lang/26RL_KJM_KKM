"""Centralized power control. Scheduling is completed before each action.

A controls BS 0, B controls an explicit ordered list of BSs, and C controls
all seven. Optional observation frames append physical-trace remaining time
and selected UE identities. History stacks oldest to newest; reset pads the
history with copies of the initial enriched observation, never a stale episode.
"""
from collections import deque
from itertools import product
from time import perf_counter
import numpy as np
from simulation_core.configuration import load_config,protection_training_targets
from .channel_generator import generate_episode
from .pf_scheduler import schedule
from .effective_channel import compute_effective_gains
from .sinr import noise_power_w, rates_from_gains
from .normalization import build_observation,enrich_observation,observation_dimensions
from .reward import reward_components,protection_reward_components,jain_fairness
from .action_profiles import validate_action_profiles

class CellularEnv:
    metadata={'render_modes':[]}
    def __init__(self,config=None,episode=None,model='C',action_mode='index',scheduler='greedy'):
        self.config=load_config(**(config or {}))
        self.episode=episode
        self.model=model.upper()
        self.action_mode=action_mode
        self.scheduler=scheduler
        levels=self.config['power_levels_w']
        configured=self.config.get('controlled_bs')
        if configured is not None:
            raw=np.asarray(configured)
            if raw.ndim!=1 or raw.dtype.kind not in 'iu' or not len(raw) or np.any(raw<0) or np.any(raw>=7) or len(set(raw.tolist()))!=len(raw):
                raise ValueError('controlled_bs must be a nonempty ordered list of unique BS indices in [0,6]')
            configured=raw.astype(int).tolist()
        if self.model=='A': expected=[0]
        elif self.model=='B':
            if configured is None: raise ValueError('Model B requires config controlled_bs')
            expected=configured
        elif self.model=='C': expected=list(range(7))
        else: raise ValueError('model must be A, B, or C')
        if configured is not None and configured!=expected:
            raise ValueError(f'Model {self.model} controls {expected}; use Model B for a different subset')
        self.controlled_bs=list(expected)
        self.uncontrolled_bs=[k for k in range(7) if k not in self.controlled_bs]
        profiles=validate_action_profiles(self.config,self.controlled_bs)
        if profiles is None:
            combinations=np.array(list(product(levels,repeat=len(self.controlled_bs))),dtype=float)
            self.action_table=np.full((len(combinations),7),self.config['p_max_w'],dtype=float)
            self.action_table[:,self.controlled_bs]=combinations
        else:
            self.action_table=profiles
        self.base_observation_dim,self.enriched_observation_dim,self.observation_dim=observation_dimensions(self.config)
        self.observation_history=int(self.config.get('observation_history',1))
        self.noise_w=noise_power_w(self.config)
        self.timings={}
        self.done=True
        self.rate_protection=bool(self.config.get('rate_protection',False))
        self.protection_multipliers={
            'network':float(self.config.get('protection_lambda_network',2.)),
            'main':float(self.config.get('protection_lambda_main',2.))}
        self._protection_totals=dict(network_se_sum=0.,reference_network_se_sum=0.,
                                    main_se_sum=0.,reference_main_se_sum=0.,window_slots=0)
        self._protection_last_current={}
        self.last_protection_statistics=None
        self._physically_terminated=False
        self._protection_advanced=False
        # Spaces are available if optional Gymnasium is installed.
        try:
            from gymnasium import spaces
            self.observation_space=spaces.Box(-np.inf,np.inf,(self.observation_dim,),np.float32)
            power_low=np.zeros(7,dtype=np.float64)
            power_low[self.uncontrolled_bs]=self.config['p_max_w']
            self.action_space=(spaces.Discrete(len(self.action_table)) if action_mode=='index' else
                spaces.MultiDiscrete([len(levels)]*len(self.controlled_bs)) if action_mode=='multidiscrete' else
                spaces.Box(power_low,np.full(7,self.config['p_max_w']),dtype=np.float64))
        except ImportError: pass

    def _time(self,name,seconds): self.timings[name]=self.timings.get(name,0.)+seconds

    def reset(self,seed=None,options=None):
        self.rng=np.random.default_rng(seed)
        if options and 'episode' in options: self.episode=options['episode']
        start=perf_counter()
        self.trace=self.episode if self.episode is not None else generate_episode(self.config,0 if seed is None else seed,episode_id=f'online_{seed}')
        self._time('channel_loading',perf_counter()-start)
        shape=self.trace['H'].shape
        expected=(7,7*self.config['ues_per_cell'],self.config['n_antennas'])
        if tuple(shape[1:])!=expected: raise ValueError(f'Invalid H axes: {shape}, expected (T,{expected})')
        self.n_slots=shape[0]
        self.limit=int(self.config.get('time_limit_slots',self.n_slots))
        if self.limit<1 or self.limit>self.n_slots: raise ValueError('Invalid time limit')
        self.avg_se=np.full(7*self.config['ues_per_cell'],self.config['pf_initial_se'],dtype=float)
        self.previous_powers=np.full(7,self.config['p_max_w'])
        self.previous_precoders=None
        self.slot=0
        self.done=False
        self._physically_terminated=False
        self._protection_advanced=False
        self._protection_totals=dict(network_se_sum=0.,reference_network_se_sum=0.,
                                    main_se_sum=0.,reference_main_se_sum=0.,window_slots=0)
        self._protection_last_current={}
        self.last_protection_statistics=None
        if self.rate_protection:
            from .rate_protection import compute_reference
            if seed is None:
                # A stochastic scheduler and its independent baseline must
                # start from the same reproducible episode RNG stream.
                self.rng=np.random.default_rng(int(self.trace.get('seed',0)))
            reference_config=dict(self.config,_reference_scheduler=self.scheduler,
                                  _reference_reset_seed=int(self.trace.get('seed',0) if seed is None else seed))
            self.protection_reference=compute_reference(reference_config,self.trace)
        self._observation_frames=deque(maxlen=self.observation_history)
        self._last_observation_slot=None
        self._prepare()
        return self.observation.copy(),self._state_info()

    def _prepare(self):
        start=perf_counter()
        self.H=np.asarray(self.trace['H'][self.slot])
        self._time('channel_loading',perf_counter()-start)
        start=perf_counter()
        self.selected,self.W=schedule(self.H,self.avg_se,self.previous_powers,
            self.previous_precoders,self.config,method=self.scheduler,slot=self.slot,rng=self.rng)
        self._time('pf_scheduling_and_zf',perf_counter()-start)
        start=perf_counter()
        self.desired,self.coupling=compute_effective_gains(self.H,self.selected,self.W)
        self._time('effective_gain',perf_counter()-start)
        self.owners=np.repeat(np.arange(7),self.config['rank'])
        base=build_observation(self.desired,self.coupling,self.selected,
            self.avg_se,self.previous_powers,self.noise_w,self.config)
        self.enriched_observation=enrich_observation(base,self.selected,self.config,
            (self.n_slots-self.slot)/self.n_slots,
            self._protection_features() if self.rate_protection else None)
        if self.enriched_observation.shape!=(self.enriched_observation_dim,):
            raise ValueError('Incorrect enriched observation dimension')
        if not self._observation_frames:
            # Repeating the initial frame avoids fake pre-episode observations.
            self._observation_frames.extend(self.enriched_observation.copy() for _ in range(self.observation_history))
        elif self._last_observation_slot==self.slot:
            self._observation_frames[-1]=self.enriched_observation.copy()
        else:
            self._observation_frames.append(self.enriched_observation.copy())
        self._last_observation_slot=self.slot
        self.observation=np.concatenate(tuple(self._observation_frames)).astype(np.float32,copy=False)
        if self.observation.shape!=(self.observation_dim,) or not np.isfinite(self.observation).all():
            raise ValueError('Nonfinite/incorrect observation')

    def decode_action(self,action):
        if self.action_mode=='index':
            a=np.asarray(action)
            if a.ndim!=0 or not np.isfinite(a) or int(a)!=a or not 0<=int(a)<len(self.action_table):
                raise ValueError('Invalid action index')
            powers=self.action_table[int(a)].copy()
        elif self.action_mode=='multidiscrete':
            indices=np.asarray(action)
            n=len(self.controlled_bs)
            if indices.shape!=(n,) or not np.isfinite(indices).all() or not np.all(indices==indices.astype(int)) or np.any(indices<0) or np.any(indices>=len(self.config['power_levels_w'])):
                raise ValueError('Invalid categorical action')
            powers=np.full(7,self.config['p_max_w'],dtype=float)
            powers[self.controlled_bs]=np.array(self.config['power_levels_w'])[indices.astype(int)]
        elif self.action_mode=='power': powers=np.asarray(action,dtype=float).copy()
        else: raise ValueError('Unknown action mode')
        if powers.shape!=(7,) or not np.isfinite(powers).all() or np.any(powers<0) or np.any(powers>self.config['p_max_w']):
            raise ValueError('Power must be a finite 7-vector in [0,Pmax]')
        if np.any(powers[self.uncontrolled_bs]!=self.config['p_max_w']):
            raise ValueError('Uncontrolled BS powers must remain at Pmax')
        return powers

    def evaluate_powers(self,powers,return_details=False):
        """Evaluate current frozen scheduling, with hypothetical PF updates only."""
        p=np.atleast_2d(np.asarray(powers,dtype=float))
        if p.ndim!=2 or p.shape[1]!=7 or not np.isfinite(p).all() or np.any(p<0) or np.any(p>self.config['p_max_w']): raise ValueError('Invalid powers')
        if np.any(p[:,self.uncontrolled_bs]!=self.config['p_max_w']):
            raise ValueError('Uncontrolled BS powers must remain at Pmax')
        sinr,rates=rates_from_gains(self.desired,self.coupling,p,self.owners,self.noise_w,self.config['bandwidth_hz'])
        se=rates/self.config['bandwidth_hz']
        actual=np.zeros((len(p),len(self.avg_se)))
        actual[:,self.selected.ravel()]=se
        next_avg=(1-self.config['pf_alpha'])*self.avg_se+self.config['pf_alpha']*actual
        per_cell=se.reshape(len(p),7,self.config['rank']).sum(-1)
        if self.rate_protection:
            parts=protection_reward_components(per_cell,p,
                self.protection_reference['network_se'][self.slot],
                self.protection_reference['main_se'][self.slot],self.protection_multipliers,
                self.slot>=int(self.config.get('protection_warmup_slots',300)),self.config,
                protection_totals=self._protection_totals)
        else:
            parts=reward_components(per_cell,p,next_avg,self.previous_powers,self.config)
        if return_details: return dict(sinr=sinr,rates_bps=rates,actual_se=actual,next_avg=next_avg,per_cell_se=per_cell,**parts)
        return parts['reward']

    def _state_info(self):
        return dict(slot=self.slot,episode_id=str(self.trace.get('episode_id','unknown')),
                    selected=self.selected.copy(),powers_previous=self.previous_powers.copy(),
                    controlled_bs=self.controlled_bs.copy(),forced_warmup=self.is_forced_warmup())

    def is_forced_warmup(self):
        """Whether the next physical transition must execute all-BS Pmax."""
        return bool(self.rate_protection and self.config.get('fixed_maximum_warmup',False)
                    and not self.done and self.slot<int(self.config.get('protection_warmup_slots',300)))

    def set_protection_multipliers(self,state):
        """Restore an episode-level dual state before reset, never mid-episode."""
        if not self.done:
            raise RuntimeError('Protection multipliers must be set before reset')
        if not isinstance(state,dict) or not {'network','main'}<=state.keys():
            raise ValueError('Protection multiplier state requires network and main')
        maximum=float(self.config.get('protection_lambda_max',50.))
        result={name:float(state[name]) for name in ('network','main')}
        if any(not np.isfinite(value) or not 0<=value<=maximum for value in result.values()):
            raise ValueError('Protection multipliers must be finite and within configured bounds')
        self.protection_multipliers=result
        return dict(result)

    def protection_stats(self):
        """Copy the measured post-warmup state without advancing either dual."""
        totals=dict(self._protection_totals)
        ratios={name+'_ratio':(totals[name+'_se_sum']/totals['reference_'+name+'_se_sum']
                              if totals['reference_'+name+'_se_sum']>0 else 1.)
                for name in ('network','main')}
        network_target,main_target=protection_training_targets(self.config)
        return dict(**totals,**ratios,**self._protection_last_current,
                    network_rate_ratio=ratios['network_ratio'],main_rate_ratio=ratios['main_ratio'],
                    warmup_slots=int(self.config.get('protection_warmup_slots',300)),
                    minimum_rate_ratio=float(self.config.get('minimum_rate_ratio',.95)),
                    minimum_main_rate_ratio=float(self.config.get('minimum_main_rate_ratio',.90)),
                    protection_training_rate_ratio=network_target,
                    protection_training_main_rate_ratio=main_target,
                    protection_reward_mode=self.config.get('protection_reward_mode','signed_lagrangian'),
                    protection_dual_decay=float(self.config.get('protection_dual_decay',0.)),
                    multipliers=dict(self.protection_multipliers))

    def _protection_features(self):
        stats=self.protection_stats()
        maximum=float(self.config.get('protection_lambda_max',50.))
        features=[self.protection_reference['network_se'][self.slot]/(7*40),
                         self.protection_reference['main_se'][self.slot]/40,
                         stats['network_ratio'],stats['main_ratio'],
                         self.protection_multipliers['network']/maximum,
                         self.protection_multipliers['main']/maximum]
        if self.config.get('observe_protection_budget',False):
            network_target,main_target=protection_training_targets(self.config)
            scale=int(self.config.get('protection_budget_scale_slots',50))
            features.extend([
                (stats['network_se_sum']-network_target*stats['reference_network_se_sum'])/(7*40*scale),
                (stats['main_se_sum']-main_target*stats['reference_main_se_sum'])/(40*scale)])
        return np.asarray(features,dtype=np.float32)

    def advance_protection_multipliers(self):
        """Update once after a full physical episode using its aggregate ratios."""
        if not self.rate_protection:
            return dict(self.protection_multipliers)
        if not self.done or not self._physically_terminated:
            raise RuntimeError('Protection dual update requires physical episode termination')
        if self._protection_advanced:
            raise RuntimeError('Protection multipliers already advanced for this episode')
        stats=self.protection_stats()
        self.last_protection_statistics=stats
        if stats['window_slots']:
            learning_rate=float(self.config.get('protection_dual_lr',2.))
            maximum=float(self.config.get('protection_lambda_max',50.))
            decay=float(self.config.get('protection_dual_decay',0.))
            network_target,main_target=protection_training_targets(self.config)
            for name,threshold in (('network',network_target),('main',main_target)):
                self.protection_multipliers[name]=float(np.clip(
                    (1-decay)*self.protection_multipliers[name]+learning_rate*(float(threshold)-stats[name+'_ratio']),0.,maximum))
        self._protection_advanced=True
        return dict(self.protection_multipliers)

    def step(self,action):
        if self.done: raise RuntimeError('reset is required after termination')
        start=perf_counter()
        powers=(np.full(7,self.config['p_max_w'],dtype=float) if self.is_forced_warmup()
                else self.decode_action(action))
        details=self.evaluate_powers(powers,True)
        reward=float(details['reward'][0])
        info=self._state_info()
        for key in ('sinr','rates_bps','actual_se','per_cell_se'):
            info[key]=details[key][0].copy()
        info['reward_terms']={k:float(details[k][0]) for k in ('se','power','fairness','switching')}
        if self.rate_protection:
            for key in ('protection_network_cost','protection_main_cost',
                        'protection_network_penalty','protection_main_penalty','protection_active'):
                info['reward_terms'][key]=float(details[key][0])
            for name in ('network','main'):
                for suffix in ('prev','next'):
                    key='protection_'+name+'_debt_'+suffix
                    if key in details:
                        info['reward_terms'][key]=float(details[key][0])
            network=float(details['per_cell_se'][0].sum())
            main=float(details['per_cell_se'][0,0])
            reference_network=float(self.protection_reference['network_se'][self.slot])
            reference_main=float(self.protection_reference['main_se'][self.slot])
            active=self.slot>=int(self.config.get('protection_warmup_slots',300))
            self._protection_last_current=dict(current_network_se=network,current_main_se=main,
                current_reference_network_se=reference_network,current_reference_main_se=reference_main,
                network_cost=float(details['protection_network_cost'][0]),
                main_cost=float(details['protection_main_cost'][0]),active=bool(active))
            for name in ('network','main'):
                for suffix in ('prev','next'):
                    key='protection_'+name+'_debt_'+suffix
                    if key in details:
                        self._protection_last_current[name+'_debt_'+suffix]=float(details[key][0])
            if active:
                self._protection_totals['window_slots']+=1
                for key,value in (('network_se_sum',network),('main_se_sum',main),
                                  ('reference_network_se_sum',reference_network),
                                  ('reference_main_se_sum',reference_main)):
                    self._protection_totals[key]+=value
            info['protection']=self.protection_stats()
        info['powers']=powers.copy()
        info['interference_w']=self.coupling@powers
        info['cross_interference_w']=self.coupling*powers[None,:]
        info['cross_interference_w'][np.arange(len(self.owners)),self.owners]=0
        self.avg_se=details['next_avg'][0].copy()
        info['average_se']=self.avg_se.copy()
        info['jain_fairness']=float(jain_fairness(self.avg_se))
        self.previous_powers=powers.copy()
        self.previous_precoders=self.W.copy()
        self.slot+=1
        terminated=self.slot>=self.n_slots
        truncated=self.slot>=self.limit and not terminated
        self.done=terminated or truncated
        self._physically_terminated=terminated
        if self.done and self.rate_protection:
            self.last_protection_statistics=self.protection_stats()
        if not terminated:
            self._prepare()  # Valid final physical observation for truncation bootstrap.
        else: self.observation=np.zeros(self.observation_dim,dtype=np.float32)
        self._time('environment_step',perf_counter()-start)
        return self.observation.copy(),reward,terminated,truncated,info

    def close(self):
        if hasattr(self.trace,'close'): self.trace.close()
