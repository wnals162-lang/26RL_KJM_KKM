"""Matched interaction budgets with an explicit teacher-init ablation."""
from __future__ import annotations
import hashlib,json
from simulation_core.configuration import load_config
from . import ROOT


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def profile(name='pilot'):
    if name not in ('smoke','pilot','full'):raise ValueError('Expected smoke, pilot or full profile')
    if name=='smoke':return dict(name=name,steps=8,training_seeds=[42],train_channel_seeds=[80101,80102],validation_channel_seeds=[80201],test_channel_seeds=[80301])
    full=name=='full'
    return dict(name=name,steps=160000 if full else 80000,training_seeds=[42,43,44],
        train_channel_seeds=list(range(221001,221021)),
        validation_channel_seeds=list(range(612001,612011)) if full else list(range(602001,602011)),
        test_channel_seeds=list(range(613001,613011)) if full else list(range(603001,603006)))



def _base_config(name='pilot'):
    p=profile(name)
    return load_config(n_bs=7,n_sites=4,scenario='UMi-StreetCanyon',channel_model='UMi_narrowband_cluster_approx_v1',
        site_isd_m=200.,cell_radius_m=200./3,bs_height_m=10.,ue_height_m=1.5,min_distance_m=10.,
        ues_per_cell=20,n_antennas=16,array_rows=4,array_cols=4,antenna_spacing_lambda=.5,
        antenna_polarizations=1,downtilt_deg=7.,downtilt_mode='mechanical_panel',
        carrier_hz=3.5e9,bandwidth_hz=20e6,noise_figure_db=7.,
        cluster_count=8,rays_per_cluster=4,ue_speed_mps=3./3.6,
        episode_slots=1000,slot_duration_s=.001,rank=4,p_max_w=10.,power_levels_w=[i*.25 for i in range(41)],
        reference_power_w=10.,pf_alpha=.01,pf_initial_se=.1,pf_epsilon=1e-9,
        rate_protection=False,fixed_maximum_warmup=False,observe_protection_budget=False,
        joint_action_profiles=None,controlled_bs=None,scheduler='greedy',candidate_ues=6,joint_scheduling=False,
        state_mode='enriched',top_k=6,observation_history=1,actor_recurrent=False,
        algorithm='shared_dqn',reward_name='service_guarded_pf',reward='service_guarded_pf',sharing_reward='shared',
        difference_utility='pf_utility_increment',reward_scale=1.,device='cpu',torch_threads=1,
        hidden_sizes=[128,128],hidden_size=128,recurrent_size=64,sequence_length=32,
        training_steps=p['steps'],validation_interval=p['steps']//4,validation_episodes=1,
        save_validation_checkpoints=True,validation_metric='pf_state_utility',evaluation_warmup_slots=300,learning_rate=3e-4,
        learning_starts=2000,train_frequency=4,batch_size=128,replay_buffer_size=100000,target_update_interval=500,
        epsilon_start=1.,epsilon_end=.05,epsilon_decay_steps=int(.7*p['steps']),
        rollout_steps=256,minibatch_size=128,update_epochs=4,entropy_coef=.01,gamma=.99,
        ppo_value_loss='huber',ppo_huber_delta=1.,ppo_clip_value_loss=False,ppo_value_clip_epsilon=.2,
        ppo_orthogonal_init=True,ppo_actor_head_gain=.01,
        power_policy='discrete',service_guard_enabled=True,actuator_guard_enabled=False,
        service_sector_target_fraction=.9,service_ue_target_fraction=.8,
        service_sector_penalty=.1,service_ue_penalty=.05,
        service_power_penalty=.002,service_slew_penalty=.01,
        max_power_step_w=2.5,max_off_slots=2,service_validation_sector_floor=.9,
        service_absolute_ue_floor_mbps=3.,service_tail_fraction=.05,
        service_validation_p05_floor_mbps=0.,validation_selection='pf_utility',
        recovery_rule='off_streak',recovery_sector_trigger_ratio=.9,recovery_sector_release_ratio=.95,
        recovery_ue_trigger_mbps=3.,recovery_ue_release_mbps=3.3,recovery_min_power_w=0.,
        service_switch_penalty=.00005,service_switch_threshold_w=.25,
        primaldual_learning=False,primaldual_lr=.5,primaldual_max=20.,
        primaldual_initial=[.2]*8,primaldual_tolerances=[.001]*7+[.005],
        teacher_pretrain=False,save_initial_checkpoint=True,use_agent_id=True,teacher_episodes=10,teacher_slots_per_episode=1000,
        teacher_pretrain_epochs=10,teacher_pretrain_lr=3e-4,teacher_sequence_length=64,
        teacher_max_grad_norm=.5,calibration_episodes=3,calibration_slots=1000,
        max_joint_actions=4096,max_exhaustive_actions=4096,coordinate_sweeps=3,optimizer_iterations=30,
        **{k:p[k] for k in ('train_channel_seeds','validation_channel_seeds','test_channel_seeds')})


def model_cases(base,name='pilot'):
    def case(label,**kwargs):
        cfg={**base,**kwargs};cfg['reward']=cfg['reward_name']
        return dict(label=label,case_id=digest(cfg)[:16],config=cfg)
    stable=dict(ppo_separate_optimizers=True,ppo_actor_learning_rate=3e-4,ppo_critic_learning_rate=1e-3,
        ppo_actor_max_grad_norm=.5,ppo_critic_max_grad_norm=.5,
        ppo_lr_schedule='linear',ppo_lr_final_fraction=.1,
        ppo_entropy_schedule='linear',ppo_entropy_final_coef=.001,
        ppo_target_kl=.02,ppo_kl_stop_factor=1.5,
        ppo_value_normalization=True,ppo_recurrent_batching=True)
    return [case('dqn',algorithm='shared_dqn'),
            case('ddqn',algorithm='shared_ddqn'),
            case('mappo_gru',algorithm='mappo',actor_recurrent=True,**stable),
            case('mappo_gru_bc',algorithm='mappo',actor_recurrent=True,teacher_pretrain=True,**stable)]


def implementation():
    files=[*ROOT.glob('umi/*.py'),*ROOT.glob('power_control/*.py'),*ROOT.glob('simulation_core/**/*.py'),ROOT/'run_experiment.py']
    return {path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files) if path.is_file()}


def base_config(name='pilot'):
    cfg=_base_config(name)
    if name=='smoke':
        cfg.update(episode_slots=4,evaluation_warmup_slots=1,training_steps=8,validation_interval=2,
            hidden_sizes=[8],hidden_size=8,recurrent_size=4,sequence_length=2,
            rollout_steps=4,minibatch_size=4,update_epochs=1,batch_size=2,
            learning_starts=2,replay_buffer_size=32,target_update_interval=4,train_frequency=1,
            cluster_count=2,rays_per_cluster=2,coordinate_sweeps=1,
            teacher_episodes=2,teacher_slots_per_episode=4,teacher_pretrain_epochs=1,
            teacher_sequence_length=2,teacher_batch_size=4,calibration_episodes=1,calibration_slots=4)
    return load_config(**cfg)
