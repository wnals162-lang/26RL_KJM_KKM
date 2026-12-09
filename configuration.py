"""Flat, serializable experiment configuration. JSON is also valid YAML."""
from pathlib import Path
import json
import math
from numbers import Integral

DEFAULT = dict(n_bs=7, ues_per_cell=10, n_antennas=8, rank=4,
    cell_radius_m=300., carrier_hz=3.5e9, bandwidth_hz=20e6,
    bs_height_m=25., ue_height_m=1.5, min_distance_m=35.,
    reference_distance_m=1., pathloss_exponent=3.5, shadow_std_db=6., rho=.95,
    episode_slots=1000, slot_duration_s=.001, p_max_w=10.,
    power_levels_w=[2.5,5.,10.], noise_figure_db=7., pf_alpha=.01,
    pf_initial_se=.1, pf_epsilon=1e-9, reference_power_w=10.,
    reward_type='C', lambda_power=1., lambda_fairness=1., w_main=1/7,
    lambda_switching=0., hidden_sizes=[128,128], learning_rate=3e-4,
    gamma=.99, batch_size=128, replay_buffer_size=100000, learning_starts=5000,
    target_update_interval=1000, epsilon_start=1., epsilon_end=.05,
    epsilon_decay_steps=100000, training_steps=200000, rollout_steps=2048,
    minibatch_size=64, update_epochs=10, entropy_coef=.01, value_coef=.5,
    gae_lambda=.95, clip_epsilon=.2, max_grad_norm=.5,
    validation_interval=10000, device='cpu', torch_threads=1,lazy_loading=True,
    observe_remaining_time=False,observe_selected_ue_ids=False,observation_history=1,
    controlled_bs=None,joint_action_profiles=None,warm_start_path=None,save_validation_checkpoints=False,
    rate_protection=False,minimum_main_rate_ratio=.90,selection_objective='energy_efficiency_bits_j',
    protection_warmup_slots=300,protection_lambda_network=2.,protection_lambda_main=2.,
    protection_dual_lr=2.,protection_lambda_max=50.,protection_reference_dir=None,
    protection_reward_mode='signed_lagrangian',protection_dual_decay=0.,
    observe_protection_budget=False,protection_budget_scale_slots=50,
    fixed_maximum_warmup=False,protection_training_rate_ratio=None,
    protection_training_main_rate_ratio=None,
    evaluation_warmup_slots=300,minimum_rate_ratio=.95,
    teacher_pretrain_steps=1500,teacher_batch_size=128,teacher_learning_rate=3e-4,
    reward_ablation_values=['A','B','C','D'],gamma_values=[0.,.5,.9,.99],
    main_weight_values=[1/7,.3,.5,.7],coordinate_max_sweeps=5,
    train_seeds=[42,43,44,45,46], train_channel_seeds=[10001,10002,10003,10004],
    validation_channel_seeds=[20001,20002], test_channel_seeds=[30001,30002,30003])

def load_config(path=None, **overrides):
    cfg = DEFAULT.copy()
    if path:
        import yaml
        cfg.update(yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {})
    cfg.update(overrides)
    cfg['pf_epsilon']=float(cfg['pf_epsilon'])
    if cfg['n_bs'] != 7:
        raise ValueError('The first-tier topology requires exactly 7 BSs.')
    if not 1 <= cfg['rank'] <= min(cfg['n_antennas'],cfg['ues_per_cell']):
        raise ValueError('rank must not exceed antennas or candidates')
    if not 0 <= cfg['rho'] <= 1 or cfg['episode_slots'] < 1:
        raise ValueError('Invalid fading correlation or episode length')
    if cfg['min_distance_m'] >= cfg['cell_radius_m']:
        raise ValueError('Minimum serving distance makes cell sampling infeasible')
    if not 0 < cfg['pf_alpha'] <= 1 or cfg['pf_initial_se'] <= 0:
        raise ValueError('PF average must start positive')
    levels = cfg['power_levels_w']
    if not levels or min(levels)<0 or max(levels)>cfg['p_max_w'] or len(set(levels))!=len(levels):
        raise ValueError('Invalid power levels')
    sets=[set(cfg[k]) for k in ('train_channel_seeds','validation_channel_seeds','test_channel_seeds')]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
        raise ValueError('Channel seed leakage across splits')
    if not isinstance(cfg['observation_history'],int) or cfg['observation_history']<1:
        raise ValueError('observation_history must be a positive integer')
    if not 0<float(cfg['minimum_rate_ratio'])<=1:
        raise ValueError('minimum_rate_ratio must be in (0,1]')
    if not 0<float(cfg['minimum_main_rate_ratio'])<=1:
        raise ValueError('minimum_main_rate_ratio must be in (0,1]')
    if int(cfg['evaluation_warmup_slots'])<0:
        raise ValueError('evaluation_warmup_slots must be nonnegative')
    for flag in ('rate_protection','fixed_maximum_warmup','observe_protection_budget'):
        if not isinstance(cfg[flag],bool):
            raise ValueError(f'{flag} must be a boolean')
    budget_scale=cfg['protection_budget_scale_slots']
    if (isinstance(budget_scale,bool) or not isinstance(budget_scale,Integral)
            or not math.isfinite(float(budget_scale)) or budget_scale<1):
        raise ValueError('protection_budget_scale_slots must be a finite positive integer')
    if cfg['observe_protection_budget'] and not cfg['rate_protection']:
        raise ValueError('observe_protection_budget requires rate_protection')
    if cfg['protection_reward_mode'] not in ('signed_lagrangian','budget_delta'):
        raise ValueError('protection_reward_mode must be signed_lagrangian or budget_delta')
    decay=cfg['protection_dual_decay']
    if isinstance(decay,bool) or not math.isfinite(float(decay)) or not 0<=float(decay)<1:
        raise ValueError('protection_dual_decay must be finite and in [0,1)')
    for key,floor in (('protection_training_rate_ratio','minimum_rate_ratio'),
                      ('protection_training_main_rate_ratio','minimum_main_rate_ratio')):
        value=cfg[key]
        if value is not None:
            if isinstance(value,bool) or not math.isfinite(float(value)) or not float(cfg[floor])<=float(value)<=1:
                raise ValueError(f'{key} must be finite and between {floor} and 1, or None')
    if cfg['rate_protection']:
        warmup=cfg['protection_warmup_slots']
        if isinstance(warmup,bool) or not isinstance(warmup,Integral) or not 0<=warmup<cfg['episode_slots']:
            raise ValueError('Invalid protection measurement window')
        if (any(not math.isfinite(float(cfg[k])) for k in
                ('protection_lambda_max','protection_dual_lr','protection_lambda_network','protection_lambda_main'))
                or cfg['protection_lambda_max']<=0 or cfg['protection_dual_lr']<0):
            raise ValueError('Invalid protection dual settings')
        if any(not 0<=cfg[k]<=cfg['protection_lambda_max'] for k in ('protection_lambda_network','protection_lambda_main')):
            raise ValueError('Initial protection multipliers must lie within their bounds')
    if cfg['joint_action_profiles'] is not None:
        from simulation_core.environment.action_profiles import validate_action_profiles
        configured=cfg.get('controlled_bs')
        validate_action_profiles(cfg,list(range(7)) if configured is None else configured)
    return cfg


def protection_training_targets(config):
    """Resolve optional training margins without changing evaluation floors."""
    network=config.get('protection_training_rate_ratio')
    main=config.get('protection_training_main_rate_ratio')
    return (float(config.get('minimum_rate_ratio',.95) if network is None else network),
            float(config.get('minimum_main_rate_ratio',.90) if main is None else main))

def write_config(path,cfg):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(cfg,indent=2),encoding='utf-8')
