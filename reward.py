"""Vectorized reward for real and hypothetical transitions, with no mutation."""
import numpy as np
from collections.abc import Mapping
from simulation_core.configuration import protection_training_targets

def jain_fairness(values):
    x=np.asarray(values,dtype=np.float64)
    return np.sum(x,axis=-1)**2 / np.maximum(x.shape[-1]*np.sum(x*x,axis=-1),1e-30)

def reward_components(per_cell_se,powers,next_avg,previous_powers,config):
    se=np.asarray(per_cell_se)
    kind=config['reward_type'].upper()
    base=(config['w_main']*se[...,0]+(1-config['w_main'])*se[...,1:].mean(-1)
          if kind=='D' else se.mean(-1))
    power=config['lambda_power']*np.mean(powers/config['p_max_w'],axis=-1) if kind in ('B','C','D') else np.zeros_like(base)
    fairness=config['lambda_fairness']*jain_fairness(next_avg) if kind in ('C','D') else np.zeros_like(base)
    switching=config['lambda_switching']*np.mean(np.abs(powers-previous_powers)/config['p_max_w'],axis=-1)
    if kind not in ('A','B','C','D'): raise ValueError('Unknown reward')
    return dict(se=base,power=-power,fairness=fairness,switching=-switching,
                reward=base-power+fairness-switching)


def protection_reward_components(per_cell_se,powers,reference_network_se,
                                 reference_main_se,multipliers,active,config,*,
                                 protection_totals=None):
    """Pure protected reward against the current independent reference.

    The default signed costs preserve the original surplus reward. budget_delta
    instead charges the change in nonnegative cumulative throughput debt. Debt
    repayment is credited only until that debt is zero; surplus earns no bonus.
    With fixed multipliers its undiscounted costs telescope over an episode.
    Only measured history and the current reference are consumed. Warmup yields
    zero reward and leaves projected measured totals unchanged in budget mode.
    """
    per_cell_se=np.asarray(per_cell_se,dtype=float)
    network_target,main_target=protection_training_targets(config)
    mode=config.get('protection_reward_mode','signed_lagrangian')
    maximum_power=float(config['p_max_w'])
    if mode=='budget_delta' and (not np.isfinite(maximum_power) or maximum_power<=0):
        raise ValueError('budget_delta requires a finite positive maximum power')
    power_fraction=np.mean(np.asarray(powers)/maximum_power,axis=-1)
    debt_debug={}
    if mode=='signed_lagrangian':
        network_cost=(network_target*reference_network_se-per_cell_se.sum(axis=-1))/7
        main_cost=(main_target*reference_main_se-per_cell_se[...,0])
    elif mode=='budget_delta':
        totals=_budget_context(protection_totals)
        candidate_powers=np.asarray(powers,dtype=float)
        current_reference=np.array([reference_network_se,reference_main_se],dtype=float)
        try:
            lambdas=np.array([multipliers['network'],multipliers['main']],dtype=float)
        except (KeyError,TypeError,ValueError) as error:
            raise ValueError('budget_delta requires network/main multipliers') from error
        if (per_cell_se.ndim<1 or per_cell_se.shape[-1]!=7 or candidate_powers.shape!=per_cell_se.shape
                or not np.isfinite(per_cell_se).all() or np.any(per_cell_se<0)
                or not np.isfinite(candidate_powers).all() or np.any(candidate_powers<0)
                or np.any(candidate_powers>maximum_power)
                or current_reference.shape!=(2,) or not np.isfinite(current_reference).all() or np.any(current_reference<0)
                or not np.isfinite([network_target,main_target]).all()
                or not 0<network_target<=1 or not 0<main_target<=1
                or lambdas.shape!=(2,) or not np.isfinite(lambdas).all() or np.any(lambdas<0)):
            raise ValueError('budget_delta requires finite nonnegative candidate rates/powers, references and finite settings')
        costs={}
        for name,target,reference,actual,scale in (
            ('network',network_target,float(reference_network_se),per_cell_se.sum(axis=-1),7.),
            ('main',main_target,float(reference_main_se),per_cell_se[...,0],1.)):
            previous=max(target*totals['reference_'+name+'_se_sum']-totals[name+'_se_sum'],0.)/scale
            previous=np.full_like(power_fraction,previous,dtype=float)
            if active:
                following=np.maximum(target*(totals['reference_'+name+'_se_sum']+reference)
                    -(totals[name+'_se_sum']+actual),0.)/scale
            else:
                following=previous.copy()
            if not np.isfinite(previous).all() or not np.isfinite(following).all():
                raise ValueError('budget_delta projected debt must remain finite')
            costs[name]=following-previous
            debt_debug['protection_'+name+'_debt_prev']=previous
            debt_debug['protection_'+name+'_debt_next']=following
        network_cost,main_cost=costs['network'],costs['main']
    else:
        raise ValueError('Unknown protection_reward_mode')
    network_penalty=-float(multipliers['network'])*network_cost if active else np.zeros_like(network_cost)
    main_penalty=-float(multipliers['main'])*main_cost if active else np.zeros_like(main_cost)
    power=-power_fraction if active else np.zeros_like(power_fraction)
    zero=np.zeros_like(power)
    return dict(se=zero,power=power,fairness=zero,switching=zero,
                power_fraction=power_fraction,protection_network_cost=network_cost,
                protection_main_cost=main_cost,protection_network_penalty=network_penalty,
                protection_main_penalty=main_penalty,
                protection_active=np.full_like(power,float(active)),
                reward=power+network_penalty+main_penalty,**debt_debug)


def _budget_context(protection_totals):
    if not isinstance(protection_totals,Mapping):
        raise ValueError('budget_delta requires protection_totals measured history')
    names=('network_se_sum','reference_network_se_sum','main_se_sum','reference_main_se_sum')
    try:
        totals={name:float(protection_totals[name]) for name in names}
    except (KeyError,ValueError,TypeError) as error:
        raise ValueError('budget_delta protection_totals requires four finite measured SE sums') from error
    if any(not np.isfinite(value) or value<0 for value in totals.values()):
        raise ValueError('budget_delta protection_totals must be finite and nonnegative')
    return totals
