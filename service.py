"""Pure service comparisons, guarded team rewards and actuator masks.

The reference EMA is supplied by an independent full-power PF trajectory on
the same current/past channels. These helpers neither construct that trajectory
nor advance any state. UE vectors are cell-major, with total sector power in W.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np


def _integer(config, name, default, *, minimum=1):
    value = config.get(name, default)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(value)


def _number(config, name, default, *, minimum=0., maximum=None, positive=False):
    value = config.get(name, default)
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a finite number')
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must be a finite number') from error
    if (not np.isfinite(value) or value < minimum or (positive and value <= 0)
            or (maximum is not None and value > maximum)):
        raise ValueError(f'{name} is outside its finite valid range')
    return value


def _array(value, width, name):
    array = np.asarray(value, dtype=np.float64)
    if (array.ndim < 1 or array.shape[-1] != width or not array.size
            or not np.isfinite(array).all() or np.any(array < 0)):
        raise ValueError(f'{name} must have a final dimension of {width} and finite nonnegative entries')
    return array


def _layout(config):
    n_bs = _integer(config, 'n_bs', 7)
    n_ues = _integer(config, 'ues_per_cell', 20)
    return n_bs, n_ues, _number(config, 'pf_epsilon', 1e-9, positive=True)


def _broadcast(arrays):
    try:
        batch = np.broadcast_shapes(*(array.shape[:-1] for array in arrays))
        return [np.broadcast_to(array, batch+(array.shape[-1],)) for array in arrays]
    except ValueError as error:
        raise ValueError('Service inputs have incompatible batch dimensions') from error


def service_statistics(avg, reference_avg, cfg):
    """Return unclipped EMA ratios and target shortfalls without mutation.

    ``avg`` and ``reference_avg`` end in ``n_bs * ues_per_cell`` and may have
    broadcastable leading batch dimensions. Sector ratios compare sums of UE
    EMAs, not averages of individual UE ratios. Only denominators below the
    fixed PF epsilon are floored; ratios have no upper clip.
    """
    n_bs, n_ues, epsilon = _layout(cfg)
    current, reference = _broadcast([
        _array(avg, n_bs*n_ues, 'avg'),
        _array(reference_avg, n_bs*n_ues, 'reference_avg')])
    sector_target = _number(cfg, 'service_sector_target_fraction', .9, maximum=1.)
    ue_target = _number(cfg, 'service_ue_target_fraction', .8, maximum=1.)
    ue_ratios = current/np.maximum(reference, epsilon)
    sector_current = current.reshape(current.shape[:-1]+(n_bs, n_ues)).sum(axis=-1)
    sector_reference = reference.reshape(reference.shape[:-1]+(n_bs, n_ues)).sum(axis=-1)
    sector_ratios = sector_current/np.maximum(sector_reference, epsilon)
    if not np.isfinite(ue_ratios).all() or not np.isfinite(sector_ratios).all():
        raise ValueError('Service ratios must remain finite')
    return dict(sector_ratios=sector_ratios, ue_ratios=ue_ratios,
                sector_deficits=np.maximum(sector_target-sector_ratios, 0.),
                ue_deficits=np.maximum(ue_target-ue_ratios, 0.))


def guarded_rewards(next_avg, reference_next, powers, previous_powers, avg_pre, cfg):
    """Return a replicated team reward vector and its unscaled diagnostics.

    The PF term is the *mean UE* log-EMA increment. Service penalties use mean
    squared positive shortfalls; power and slew use total-sector watts divided
    by the physical maximum (10 W in the declared study). Surplus service
    yields no negative penalty. A candidate query never updates EMA/history.
    """
    n_bs, n_ues, epsilon = _layout(cfg)
    p_max = _number(cfg, 'p_max_w', 10., positive=True)
    following, reference, pre, p, previous = _broadcast([
        _array(next_avg, n_bs*n_ues, 'next_avg'),
        _array(reference_next, n_bs*n_ues, 'reference_next'),
        _array(avg_pre, n_bs*n_ues, 'avg_pre'),
        _array(powers, n_bs, 'powers'),
        _array(previous_powers, n_bs, 'previous_powers')])
    if np.any(p > p_max) or np.any(previous > p_max):
        raise ValueError('Powers must stay within the physical sector maximum')
    statistics = service_statistics(following, reference, cfg)
    pf_increment = (np.log(following+epsilon)-np.log(pre+epsilon)).mean(axis=-1)
    sector_penalty = _number(cfg, 'service_sector_penalty', .1)*np.square(statistics['sector_deficits']).mean(axis=-1)
    ue_penalty = _number(cfg, 'service_ue_penalty', .05)*np.square(statistics['ue_deficits']).mean(axis=-1)
    power_penalty = _number(cfg, 'service_power_penalty', .002)*np.square(p/p_max).mean(axis=-1)
    slew_penalty = _number(cfg, 'service_slew_penalty', .01)*np.square((p-previous)/p_max).mean(axis=-1)
    penalty = sector_penalty+ue_penalty+power_penalty+slew_penalty
    objective = pf_increment-penalty
    raw = np.repeat(objective[..., None], n_bs, axis=-1)
    if not np.isfinite(raw).all():
        raise ValueError('Guarded rewards must remain finite')
    diagnostics = {f'service_{key}': value for key, value in statistics.items()}
    diagnostics.update(service_pf_mean_increment=pf_increment,
                       service_sector_penalty=sector_penalty,
                       service_ue_penalty=ue_penalty,
                       service_power_penalty=power_penalty,
                       service_slew_penalty=slew_penalty,
                       service_total_penalty=penalty)
    return raw, diagnostics


def service_absolute_statistics(avg, cfg):
    """Absolute EMA-UE service and per-sector fifth percentiles, in Mbps.

    ``ue_tail_cost`` is the mean of the largest ``ceil(fraction * U)`` squared
    normalized absolute shortfalls. It is one network-wide upper-tail cost,
    not a mean over all UEs and not a ratio to a weak reference UE.
    """
    n_bs, n_ues, _ = _layout(cfg)
    current = _array(avg, n_bs*n_ues, 'avg')
    bandwidth = _number(cfg, 'bandwidth_hz', 20e6, positive=True)
    floor = _number(cfg, 'service_absolute_ue_floor_mbps', 3., positive=True)
    fraction = _number(cfg, 'service_tail_fraction', .05, positive=True, maximum=1.)
    mbps = current*(bandwidth/1e6)
    if not np.isfinite(mbps).all():
        raise ValueError('Absolute EMA service must remain finite')
    deficits = np.maximum((floor-mbps)/floor, 0.)
    count = int(np.ceil(fraction*(n_bs*n_ues)))
    squared = np.square(deficits)
    largest = np.partition(squared, squared.shape[-1]-count, axis=-1)[..., -count:]
    return dict(ue_ema_mbps=mbps,
                sector_p05_mbps=np.percentile(mbps.reshape(mbps.shape[:-1]+(n_bs, n_ues)),
                                              5., axis=-1),
                ue_absolute_deficits=deficits,
                ue_tail_cost=largest.mean(axis=-1), tail_count=count)


def constraint_costs(avg, reference_avg, cfg):
    """Return [..., n_bs+1] nonnegative costs without applying multipliers.

    Every sector has its own squared positive reference-ratio shortfall. The
    final entry is the absolute EMA-UE upper-tail cost. Costs are dimensionless
    and are never divided by reward_scale or averaged across sectors here.
    """
    statistics = service_statistics(avg, reference_avg, cfg)
    absolute = service_absolute_statistics(avg, cfg)
    sector = np.square(statistics['sector_deficits'])
    tail = np.broadcast_to(absolute['ue_tail_cost'], sector.shape[:-1])
    return np.concatenate((sector, tail[..., None]), axis=-1)


def _recovery_flags(value, n_bs):
    flags = np.asarray(value)
    if flags.ndim < 1 or flags.shape[-1] != n_bs or not flags.size or flags.dtype.kind != 'b':
        raise ValueError('recovery_active must contain boolean flags per sector')
    return flags


def service_recovery_state(avg, reference_avg, recovery_active, cfg):
    """Advance only the supplied causal PRE-EMA recovery flags, without mutation.

    A sector enters recovery on either relative or absolute service failure.
    An active sector exits only after both higher release thresholds hold.
    This has no clock, consecutive-OFF quota, future reference or power input.
    """
    n_bs, n_ues, _ = _layout(cfg)
    current, reference, active = _broadcast([
        _array(avg, n_bs*n_ues, 'avg'),
        _array(reference_avg, n_bs*n_ues, 'reference_avg'),
        _recovery_flags(recovery_active, n_bs)])
    trigger_ratio = _number(cfg, 'recovery_sector_trigger_ratio', .9, maximum=1.)
    release_ratio = _number(cfg, 'recovery_sector_release_ratio', .95, maximum=1.)
    trigger_mbps = _number(cfg, 'recovery_ue_trigger_mbps', 3., positive=True)
    release_mbps = _number(cfg, 'recovery_ue_release_mbps', 3.3, positive=True)
    if release_ratio < trigger_ratio or release_mbps < trigger_mbps:
        raise ValueError('Recovery release thresholds must be >= trigger thresholds')
    ratios = service_statistics(current, reference, cfg)['sector_ratios']
    p05 = service_absolute_statistics(current, cfg)['sector_p05_mbps']
    triggered = (ratios < trigger_ratio) | (p05 < trigger_mbps)
    released = (ratios >= release_ratio) & (p05 >= release_mbps)
    return np.where(active, ~released, triggered)


def actuator_bounds(previous_power, recovery_active, cfg):
    """Return [..., sector, (lower, upper)] physical bounds for the new rule.

    Slew bounds are intersected with [0, Pmax]. Recovery requires a reachable
    minimum power, not a periodic nonzero pulse or a monotonic power increase.
    Thus from 0 W a 1 W floor is used; a previous 5 W does not force >=5 W.
    """
    n_bs, _, _ = _layout(cfg)
    maximum = _number(cfg, 'p_max_w', 10., positive=True)
    step = _number(cfg, 'max_power_step_w', 2.5, positive=True)
    minimum = _number(cfg, 'recovery_min_power_w', 1., maximum=maximum)
    previous, active = _broadcast([
        _array(previous_power, n_bs, 'previous_power'),
        _recovery_flags(recovery_active, n_bs)])
    if np.any(previous > maximum):
        raise ValueError('previous_power exceeds the physical sector maximum')
    lower = np.maximum(previous-step, 0.)
    upper = np.minimum(previous+step, maximum)
    reachable_minimum = np.minimum(minimum, upper)
    lower = np.where(active, np.maximum(lower, reachable_minimum), lower)
    return np.stack((lower, upper), axis=-1)


def constrained_rewards(next_avg, reference_next, powers, previous_powers, avg_pre, cfg):
    """Base team reward plus separate costs for an external constrained learner.

    Costs are returned exactly once and are not subtracted here. There is no
    hard service guarantee: any multiplier updates belong to the TRAIN learner.
    The reward contains only mean-UE log-PF gain, power, slew and switch costs.
    """
    n_bs, n_ues, epsilon = _layout(cfg)
    maximum = _number(cfg, 'p_max_w', 10., positive=True)
    following, reference, pre, p, previous = _broadcast([
        _array(next_avg, n_bs*n_ues, 'next_avg'),
        _array(reference_next, n_bs*n_ues, 'reference_next'),
        _array(avg_pre, n_bs*n_ues, 'avg_pre'),
        _array(powers, n_bs, 'powers'),
        _array(previous_powers, n_bs, 'previous_powers')])
    if np.any(p > maximum) or np.any(previous > maximum):
        raise ValueError('Powers must stay within the physical sector maximum')
    pf_increment = (np.log(following+epsilon)-np.log(pre+epsilon)).mean(axis=-1)
    delta = np.abs(p-previous)
    threshold = _number(cfg, 'service_switch_threshold_w', .25)
    power_penalty = _number(cfg, 'service_power_penalty', .0002)*np.square(p/maximum).mean(axis=-1)
    slew_penalty = _number(cfg, 'service_slew_penalty', .001)*np.square(delta/maximum).mean(axis=-1)
    switch_fraction = (delta > threshold).mean(axis=-1)
    switch_penalty = _number(cfg, 'service_switch_penalty', .00005)*switch_fraction
    penalty = power_penalty+slew_penalty+switch_penalty
    raw = np.repeat((pf_increment-penalty)[..., None], n_bs, axis=-1)
    statistics = service_statistics(following, reference, cfg)
    absolute = service_absolute_statistics(following, cfg)
    costs = constraint_costs(following, reference, cfg)
    if not np.isfinite(raw).all() or not np.isfinite(costs).all():
        raise ValueError('Constrained rewards and costs must remain finite')
    diagnostics = {f'service_{key}': value for key, value in statistics.items()}
    diagnostics.update(service_pf_mean_increment=pf_increment,
                       service_sector_p05_mbps=absolute['sector_p05_mbps'],
                       service_absolute_ue_deficits=absolute['ue_absolute_deficits'],
                       service_power_penalty=power_penalty,
                       service_slew_penalty=slew_penalty,
                       service_switch_fraction=switch_fraction,
                       service_switch_penalty=switch_penalty,
                       service_total_penalty=penalty, constraint_costs=costs)
    return raw, diagnostics


def allowed_power_mask(previous_power, off_streak, cfg, *, recovery_active=None):
    """Return causal [..., BS, level] validity without choosing or changing power.

    With the optional guard enabled, a candidate can change by at most the
    configured watts and exact zero is unavailable after ``max_off_slots``
    consecutive zero-power slots. Infeasible actuator/grid combinations raise
    rather than silently overriding either rule. No distribution quotas apply.
    """
    n_bs, _, _ = _layout(cfg)
    p_max = _number(cfg, 'p_max_w', 10., positive=True)
    previous = _array(previous_power, n_bs, 'previous_power')
    levels = np.asarray(cfg.get('power_levels_w', [2.5, 5., 10.]), dtype=np.float64)
    if (levels.ndim != 1 or not len(levels) or not np.isfinite(levels).all()
            or np.any(levels < 0) or np.any(levels > p_max) or len(np.unique(levels)) != len(levels)):
        raise ValueError('power_levels_w must be unique finite physical sector powers')
    if np.any(previous > p_max):
        raise ValueError('previous_power exceeds the physical sector maximum')
    streak = np.asarray(off_streak)
    if (streak.ndim < 1 or streak.shape[-1] != n_bs or streak.dtype.kind not in 'iu'
            or np.any(streak < 0)):
        raise ValueError('off_streak must contain nonnegative integer counts per sector')
    previous, streak = _broadcast([previous, streak])
    enabled = cfg.get('actuator_guard_enabled', False)
    if not isinstance(enabled, (bool, np.bool_)):
        raise ValueError('actuator_guard_enabled must be boolean')
    mask = np.ones(previous.shape+(len(levels),), dtype=bool)
    if not enabled:
        return mask
    rule = cfg.get('recovery_rule', 'off_streak')
    if rule == 'service_hysteresis':
        if recovery_active is None:
            raise ValueError('service_hysteresis requires causal recovery_active flags')
        bounds = actuator_bounds(previous, recovery_active, cfg)
        mask = ((levels >= bounds[..., :1]-1e-12)
                & (levels <= bounds[..., 1:]+1e-12))
        if np.any(~mask.any(axis=-1)):
            raise ValueError('Actuator guard leaves a sector without a valid power level')
        return mask
    if rule != 'off_streak':
        raise ValueError('recovery_rule must be off_streak or service_hysteresis')
    max_step = _number(cfg, 'max_power_step_w', 2.5, positive=True)
    max_off = _integer(cfg, 'max_off_slots', 2, minimum=0)
    mask &= np.abs(levels-previous[..., None]) <= max_step+1e-12
    mask &= ~((streak[..., None] >= max_off) & (levels == 0.))
    if np.any(~mask.any(axis=-1)):
        raise ValueError('Actuator guard leaves a sector without a valid power level')
    return mask
