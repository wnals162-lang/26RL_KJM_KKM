"""Pure reward definitions on one frozen seven-cell physical scheduling state.

Rates are spectral efficiencies (bit/s/Hz), and powers are total BS watts. The
effective gains already include equal stream-power splitting and normalized ZF
beams. Counterfactuals mute one BS without changing users or beams. No reward
normalizer is estimated here: reward_scale is supplied by the TRAIN-only study
calibration and remains frozen during evaluation.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np

from simulation_core.environment.sinr import rates_from_gains
from .service import guarded_rewards,constrained_rewards


REWARD_NAMES = (
    'local_sum_rate', 'global_sum_rate', 'pf_weighted_sum_rate',
    'interference_pricing', 'difference', 'pf_utility_increment', 'service_guarded_pf',
    'service_constrained_pf',
)


def _finite_array(value, shape, name, *, nonnegative=True):
    array=np.asarray(value,dtype=np.float64)
    if array.shape!=shape or not np.isfinite(array).all() or (nonnegative and np.any(array<0)):
        qualifier='finite nonnegative' if nonnegative else 'finite'
        raise ValueError(f'{name} must have shape {shape} and {qualifier} entries')
    return array


def _reward_name(config):
    name=config.get('reward_name',config.get('research_reward',config.get('reward','local_sum_rate')))
    if name not in REWARD_NAMES:
        raise ValueError(f'Unknown research reward: {name!r}')
    return name


def compute_rewards(details, powers, config, weights, avg_pre, selected, coupling,
                    owners, noise_w, desired, *, reference_next=None, previous_powers=None):
    """Return vectorized rewards and their unnormalized baseline objective.

    ``weights`` are *full UE* weights frozen before the action (normally
    1/(avg_pre+pf_epsilon); unit weights permit a sum-rate control). ``selected`` identifies the frozen scheduled
    group for this batch; callers choosing different groups evaluate batches
    separately. ``utility`` is always mean(raw_rewards) across the seven agents,
    while ``central_reward`` is that utility divided by the frozen reward_scale.

    Pricing is an explicitly labeled MU-MIMO adaptation: own-cell weighted SE
    less the exact weighted SE gains to the Top-K *other* victim cells when this BS is muted.
    The original paper's complete timing and single-link model are not reproduced.
    """
    name=_reward_name(config)
    scale=float(config.get('reward_scale',1.))
    epsilon=float(config.get('pf_epsilon',1e-9))
    alpha=float(config.get('pf_alpha',.01))
    bandwidth=float(config.get('bandwidth_hz',20e6))
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('reward_scale must be finite and positive; evaluation cannot fit it')
    if not np.isfinite(epsilon) or epsilon<=0 or not np.isfinite(alpha) or not 0<alpha<=1:
        raise ValueError('PF epsilon/alpha must be finite, with epsilon>0 and alpha in (0,1]')
    if not np.isfinite(bandwidth) or bandwidth<=0 or not np.isfinite(noise_w) or noise_w<=0:
        raise ValueError('Bandwidth and noise power must be finite and positive')
    p=np.atleast_2d(np.asarray(powers,dtype=np.float64))
    if p.ndim!=2 or p.shape[1]!=7 or not len(p) or not np.isfinite(p).all() or np.any(p<0):
        raise ValueError('powers must be a finite nonnegative candidate-by-seven matrix')
    n=len(p)
    pre=np.asarray(avg_pre,dtype=np.float64)
    if pre.ndim!=1 or not len(pre) or not np.isfinite(pre).all() or np.any(pre<0):
        raise ValueError('avg_pre must be a finite nonnegative full-UE vector')
    chosen=np.asarray(selected)
    if (chosen.ndim!=2 or chosen.shape[0]!=7 or chosen.shape[1]<1 or chosen.dtype.kind not in 'iu'
            or np.any(chosen<0) or np.any(chosen>=len(pre)) or len(np.unique(chosen))!=chosen.size):
        raise ValueError('selected must contain seven nonempty groups of unique global UE indices')
    rank=chosen.shape[1]
    q=chosen.size
    owner=np.asarray(owners)
    if owner.shape!=(q,) or not np.array_equal(owner,np.repeat(np.arange(7),rank)):
        raise ValueError('owners must match cell-major selected stream order')
    gain=_finite_array(desired,(q,),'desired')
    cross=_finite_array(coupling,(q,7),'coupling')
    frozen_weights=_finite_array(weights,pre.shape,'weights')
    stream_value=details.get('stream_se')
    if stream_value is None and 'rates_bps' in details:
        stream_value=np.asarray(details['rates_bps'])/bandwidth
    if stream_value is None and 'sinr' in details:
        stream_value=np.log1p(np.asarray(details['sinr']))/np.log(2.)
    if stream_value is None:
        raise ValueError('details must supply stream_se, rates_bps, or sinr')
    stream=_finite_array(stream_value,(n,q),'stream_se')
    cell=_finite_array(details['per_cell_se'],(n,7),'per_cell_se')
    actual=_finite_array(details['actual_se'],(n,len(pre)),'actual_se')
    following=_finite_array(details['next_avg'],(n,len(pre)),'next_avg')
    if (not np.allclose(cell,stream.reshape(n,7,rank).sum(axis=-1),rtol=1e-7,atol=1e-10)
            or not np.allclose(actual[:,chosen.ravel()],stream,rtol=1e-7,atol=1e-10)
            or not np.allclose(following,(1-alpha)*pre+alpha*actual,rtol=1e-7,atol=1e-10)):
        raise ValueError('Reward details must use the frozen selection and hypothetical PF update')
    selected_weights=frozen_weights[chosen.ravel()]
    weighted_cell=(stream*selected_weights).reshape(n,7,rank).sum(axis=-1)
    log_pre=np.log(pre+epsilon).sum()
    utility_increment=np.log(following+epsilon).sum(axis=-1)-log_pre
    metadata=dict(name=name,reward_scale=scale,
                  normalization='fixed supplied scale; no evaluation fitting',
                  rate_units='spectral_efficiency_bit_per_s_per_Hz',
                  power_units='total_BS_watts',weights_time='pre_action',
                  baseline_objective='mean raw per-agent reward',
                  wsr_oracle_supported=name in ('local_sum_rate','global_sum_rate','pf_weighted_sum_rate'))
    extras={}
    if name=='local_sum_rate':
        raw=cell.copy()
    elif name=='global_sum_rate':
        raw=np.repeat(cell.sum(axis=-1)[:,None],7,axis=1)
    elif name=='pf_weighted_sum_rate':
        raw=weighted_cell
    elif name=='pf_utility_increment':
        raw=np.repeat(utility_increment[:,None],7,axis=1)
    elif name=='service_guarded_pf':
        if reference_next is None or previous_powers is None:
            raise ValueError('service_guarded_pf requires reference_next and previous_powers')
        raw,extras=guarded_rewards(following,reference_next,p,previous_powers,pre,config)
        metadata.update(
            interpretation='mean-UE log-PF EMA increment minus squared independent-reference service deficits, normalized power and slew penalties',
            service_reference='independent full-power PF EMA on current and past channels',
            service_ratio_clipping='none; denominator floored by fixed pf_epsilon',
            pf_aggregation='mean over all UEs; legacy pf_utility_increment retains its sum')
    elif name=='service_constrained_pf':
        if reference_next is None or previous_powers is None:
            raise ValueError('service_constrained_pf requires reference_next and previous_powers')
        raw,extras=constrained_rewards(following,reference_next,p,previous_powers,pre,config)
        metadata.update(
            interpretation='mean-UE log-PF EMA increment minus physical power, slew and switch penalties; service constraints are separate costs',
            service_reference='independent full-power PF EMA on current and past channels',
            constraint_order=[f'sector_{i+1}' for i in range(7)]+['absolute_ue_upper_tail'],
            constraint_units='dimensionless squared positive shortfalls; not divided by reward_scale',
            constraint_multiplier_application='external TRAIN learner only; not included in base rewards',
            pf_aggregation='mean over all UEs; legacy pf_utility_increment retains its sum')
    else:
        # All N*7 mute-one-BS counterfactuals are one batched physical SINR call.
        # The supplied gains, groups, beams, noise and PRE weights stay frozen.
        muted=np.repeat(p[:,None,:],7,axis=1)
        agents=np.arange(7)
        muted[:,agents,agents]=0.
        _,cf_rates=rates_from_gains(gain,cross,muted.reshape(n*7,7),owner,float(noise_w),bandwidth)
        cf_stream=(cf_rates/bandwidth).reshape(n,7,q)
        cf_cell=cf_stream.reshape(n,7,7,rank).sum(axis=-1)
        extras['counterfactual_per_cell_se']=cf_cell
        if name=='interference_pricing':
            top_k=config.get('pricing_top_k',config.get('top_k',2))
            if isinstance(top_k,bool) or not isinstance(top_k,Integral) or not 0<=top_k<=6:
                raise ValueError('pricing_top_k must be an integer in [0,6]')
            pricing_weight=float(config.get('pricing_weight',1.))
            if not np.isfinite(pricing_weight) or pricing_weight<0:
                raise ValueError('pricing_weight must be finite and nonnegative')
            cf_weighted_cell=(cf_stream*selected_weights).reshape(n,7,7,rank).sum(axis=-1)
            losses=np.maximum(cf_weighted_cell-weighted_cell[:,None,:],0.)
            losses[:,agents,agents]=0.
            ranking=losses.copy()
            ranking[:,agents,agents]=-np.inf
            victims=np.argsort(-ranking,axis=-1,kind='stable')[...,:int(top_k)]
            price=np.take_along_axis(losses,victims,axis=-1).sum(axis=-1)
            raw=weighted_cell-pricing_weight*price
            extras.update(pricing_cost=price,pricing_victims=victims,pricing_victim_losses=losses)
            metadata.update(pricing_top_k=int(top_k),pricing_weight=pricing_weight,
                pricing_adaptation=True,
                interpretation='own PRE-weighted SE minus exact Top-K other-cell PRE-weighted mute-one-BS externality; frozen MU-MIMO groups/beams; adaptation of pricing equations without delayed feedback')
        else:
            objective=config.get('difference_utility','sum_rate')
            if objective in ('sum_rate','global_sum_rate'):
                factual=cell.sum(axis=-1)
                counterfactual=cf_cell.sum(axis=-1)
            elif objective=='pf_weighted_sum_rate':
                factual=weighted_cell.sum(axis=-1)
                counterfactual=(cf_stream*selected_weights).sum(axis=-1)
            elif objective in ('pf_utility','pf_utility_increment'):
                cf_actual=np.zeros((n,7,len(pre)),dtype=np.float64)
                cf_actual[:,:,chosen.ravel()]=cf_stream
                cf_next=(1-alpha)*pre+alpha*cf_actual
                factual=utility_increment
                counterfactual=np.log(cf_next+epsilon).sum(axis=-1)-log_pre
            else:
                raise ValueError('difference_utility must be sum_rate, pf_weighted_sum_rate, or pf_utility')
            raw=factual[:,None]-counterfactual
            metadata.update(difference_utility=objective,
                            interpretation='global frozen-state utility minus same utility with this BS muted')
    raw=np.asarray(raw,dtype=np.float64)
    utility=raw.mean(axis=-1)
    if raw.shape!=(n,7) or not np.isfinite(raw).all():
        raise ValueError('Reward computation produced an invalid per-agent reward matrix')
    return dict(raw_rewards=raw,rewards=raw/scale,utility=utility,central_reward=utility/scale,
                reward_metadata=metadata,weighted_cell_se=weighted_cell,
                pf_utility_increment=utility_increment,**extras)
