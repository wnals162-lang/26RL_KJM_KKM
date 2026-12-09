"""TRAIN-only coordinate demonstrations and actor-only behavioral cloning.

The teacher has its own causal PF history in each episode. Dense categorical
and hybrid actors consume the same immutable 41-level demonstration cache.
The hybrid ON-density uses normalized targets clipped to [.001,.999] for BC
only: an approximation to endpoint demonstrations, never a runtime power clamp.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from simulation_core.configuration import load_config
from . import ROOT
from .baselines import choose
from .environment import ResearchEnv
from umi.service_reference import _channel_identity, _io_path

VERSION = 1
ARRAY_NAMES = ('local', 'global', 'masks', 'bounds', 'powers', 'actions',
               'episode_start', 'episode_index', 'slot_index', 'episode_ids', 'seeds')
_NON_ENVIRONMENT = set(('algorithm hidden_sizes hidden_size actor_recurrent recurrent_size sequence_length use_agent_id '
    'learning_rate gamma batch_size replay_buffer_size learning_starts target_update_interval '
    'epsilon_start epsilon_end epsilon_decay_steps training_steps rollout_steps minibatch_size '
    'update_epochs entropy_coef value_coef gae_lambda clip_epsilon max_grad_norm '
    'device torch_threads lazy_loading warm_start_path save_validation_checkpoints '
    'train_seeds train_channel_seeds reward_ablation_values gamma_values main_weight_values '
    'sharing_reward centralized_critic service_reference_root output_dir run_dir '
    'fixed_maximum_warmup_steps critic_warmup_steps protocol_sha256').split())


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(str(value.dtype).encode()+_json(list(value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with _io_path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(name+' must be a positive integer')
    return int(value)


def _environment_config(config):
    """Retain environment knobs, canonicalize teacher policy, omit learner knobs."""
    resolved = load_config(**dict(config))
    excluded_prefixes = ('teacher_', 'ppo_', 'primaldual_', 'validation_', 'test_', 'critic_warmup_')
    env = {key: value for key, value in resolved.items()
           if key not in _NON_ENVIRONMENT and not key.startswith(excluded_prefixes)}
    env.update(power_policy='discrete', teacher_pretrain=False,
        actuator_guard_enabled=False, primaldual_learning=False,
        service_guard_enabled=True, reward_name='service_guarded_pf', reward='service_guarded_pf',
        reward_scale=1.,
        power_levels_w=(np.arange(41, dtype=float)/4).tolist(), p_max_w=10.)
    if env.get('joint_scheduling', False):
        raise ValueError('Coordinate teacher requires fixed PF groups, not joint scheduling')
    return env


def _train_episode(episode):
    identifier = str(episode.get('episode_id', ''))
    split = episode.get('split')
    if split is not None and str(split).lower() != 'train':
        raise ValueError('Teacher demonstrations accept TRAIN episodes only')
    if identifier.lower().startswith(('val_', 'validation_', 'test_')) or (
            split is None and not identifier.lower().startswith('train_')):
        raise ValueError('Teacher demonstrations require a TRAIN split or train_ episode_id')
    if not identifier:
        raise ValueError('Teacher episode_id is required')
    return identifier


def _identity(config, episodes):
    canonical = _environment_config(config)
    slots = _positive(config.get('teacher_slots_per_episode', 1000), 'teacher_slots_per_episode')
    records = []
    for episode in episodes:
        identifier = _train_episode(episode)
        records.append(dict(episode_id=identifier, seed=int(episode['seed']), split='train',
            slots=min(slots, int(episode['H'].shape[0])), channel=_channel_identity(episode),
            geometry={key: _array_sha(episode[key]) for key in
                ('bs_positions', 'ue_positions', 'serving_cell', 'beta') if key in episode}))
    files = ('power_control/distillation.py', 'power_control/environment.py', 'power_control/observations.py',
             'power_control/rewards.py', 'power_control/service.py', 'power_control/baselines.py',
             'umi/service_reference.py', 'simulation_core/environment/cellular_env.py',
             'simulation_core/environment/pf_scheduler.py', 'simulation_core/environment/effective_channel.py')
    identity = dict(version=VERSION, method='independent causal coordinate teacher',
        split='train', environment_config=canonical, episodes=records,
        implementation_sha256={name: _file_sha(ROOT/name) for name in files})
    return identity, hashlib.sha256(_json(identity).encode()).hexdigest()


def _validate_arrays(arrays, identity):
    local, masks, bounds = arrays['local'], arrays['masks'], arrays['bounds']
    if local.ndim != 3 or local.shape[0] < 1 or local.shape[1] != 7:
        raise ValueError('Teacher local observations must have shape (T,7,D)')
    steps, agents = local.shape[:2]
    shapes = {'masks': (steps, agents, 41), 'bounds': (steps, agents, 2),
        'powers': (steps, agents), 'actions': (steps, agents),
        'episode_start': (steps,), 'episode_index': (steps,), 'slot_index': (steps,)}
    for key, shape in shapes.items():
        if arrays[key].shape != shape:
            raise ValueError('Teacher '+key+' has invalid shape')
    if arrays['global'].ndim != 2 or len(arrays['global']) != steps:
        raise ValueError('Teacher global observations have invalid shape')
    for key in ('local', 'global', 'bounds', 'powers'):
        if not np.isfinite(arrays[key]).all():
            raise ValueError('Teacher '+key+' contains nonfinite values')
    if masks.dtype != np.bool_ or not masks.any(-1).all() or arrays['episode_start'].dtype != np.bool_:
        raise ValueError('Teacher masks and episode starts must be valid booleans')
    actions = arrays['actions']
    if not np.issubdtype(actions.dtype, np.integer) or (actions < 0).any() or (actions >= 41).any():
        raise ValueError('Teacher actions must be integer grid indices')
    if not np.take_along_axis(masks, actions[..., None], axis=-1).all():
        raise ValueError('Teacher demonstration contains an illegal action')
    if not np.array_equal(arrays['powers'], actions/4.):
        raise ValueError('Teacher powers differ from their discrete action indices')
    if (bounds[..., 1] <= bounds[..., 0]).any() or (arrays['powers'] < bounds[..., 0]).any() or (arrays['powers'] > bounds[..., 1]).any():
        raise ValueError('Teacher powers must belong to positive-width bounds')
    records = identity['episodes']
    if arrays['episode_ids'].tolist() != [row['episode_id'] for row in records] or arrays['seeds'].tolist() != [row['seed'] for row in records]:
        raise ValueError('Teacher episode identity arrays differ from provenance')
    offset = 0
    for index, record in enumerate(records):
        _train_episode(record)
        length = int(record['slots'])
        part = slice(offset, offset+length)
        if not (arrays['episode_index'][part] == index).all() or not np.array_equal(arrays['slot_index'][part], np.arange(length)):
            raise ValueError('Teacher episode order or contiguous slots changed')
        starts = np.zeros(length, dtype=bool); starts[0] = True
        if not np.array_equal(arrays['episode_start'][part], starts):
            raise ValueError('Teacher recurrent episode boundaries changed')
        offset += length
    if offset != steps or identity.get('split') != 'train':
        raise ValueError('Teacher cache must cover exactly its declared TRAIN steps')


def load_teacher_dataset(path, expected_identity=None, expected_key=None):
    """Read and verify immutable data; this path never runs an environment."""
    with np.load(_io_path(path), allow_pickle=False) as stored:
        if int(stored['format_version']) != VERSION:
            raise ValueError('Teacher cache version differs')
        identity = json.loads(str(stored['identity_json'].item()))
        key = str(stored['cache_key'].item())
        if key != hashlib.sha256(_json(identity).encode()).hexdigest():
            raise ValueError('Teacher provenance checksum changed')
        if (expected_key is not None and key != expected_key) or (expected_identity is not None and identity != expected_identity):
            raise ValueError('Teacher cache key/provenance differs from requested data')
        arrays = {name: stored[name].copy() for name in ARRAY_NAMES}
        checksums = json.loads(str(stored['array_sha256_json'].item()))
    if checksums != {name: _array_sha(value) for name, value in arrays.items()}:
        raise ValueError('Teacher array checksum changed')
    _validate_arrays(arrays, identity)
    return arrays, identity, key


def _metadata(path, arrays, identity, key):
    return dict(dataset_path=str(Path(path).resolve()), cache_key=key,
        cache_sha256=_file_sha(path), rows=len(arrays['local']), physical_steps=len(arrays['local']),
        agent_samples=int(np.prod(arrays['actions'].shape)), split='train',
        episode_ids=arrays['episode_ids'].tolist(), seeds=arrays['seeds'].tolist(),
        episodes=len(arrays['episode_ids']), array_sha256={name: _array_sha(value) for name, value in arrays.items()},
        teacher_configuration=identity['environment_config'], provenance=identity)


def collect_teacher_dataset(cfg, episodes, cache_path):
    """Explicit parent-process preparation; atomically publish without overwrite."""
    episodes = list(episodes)
    for episode in episodes:
        _train_episode(episode)  # Reject mixed TRAIN/VAL/TEST inputs before selecting.
    count = _positive(cfg.get('teacher_episodes', 10), 'teacher_episodes')
    selected = episodes[:count]
    if not selected:
        raise ValueError('Teacher requires at least one TRAIN episode')
    identifiers = [_train_episode(episode) for episode in selected]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Teacher episode IDs must be unique')
    identity, key = _identity(cfg, selected)
    target = _io_path(cache_path)
    if target.exists():
        arrays, _, _ = load_teacher_dataset(target, identity, key)
        return _metadata(cache_path, arrays, identity, key)
    collected = {name: [] for name in ARRAY_NAMES[:-2]}
    for index, (episode, record) in enumerate(zip(selected, identity['episodes'])):
        teacher_config = dict(identity['environment_config'])
        teacher_config['service_reference_root'] = cfg.get('service_reference_root')
        env = ResearchEnv(teacher_config, episode)
        try:
            observation, _ = env.reset(seed=record['seed'])
            for slot in range(record['slots']):
                actions, continuous, _ = choose(env, 'coordinate')
                if continuous:
                    raise ValueError('Teacher must execute discrete 41-level coordinate actions')
                collected['local'].append(np.asarray(observation['local'], np.float32).copy())
                collected['global'].append(np.asarray(observation['global'], np.float32).copy())
                collected['masks'].append(np.asarray(observation['action_mask'], bool).copy())
                collected['bounds'].append(np.asarray(observation.get('power_bounds', np.tile([0., 10.], (7, 1))), np.float64).copy())
                collected['actions'].append(np.asarray(actions, np.int64).copy())
                collected['powers'].append(np.asarray(actions, np.float64)/4.)
                collected['episode_start'].append(slot == 0)
                collected['episode_index'].append(index)
                collected['slot_index'].append(slot)
                observation, _, terminated, truncated, _ = env.step(actions)
                if (terminated or truncated) and slot+1 != record['slots']:
                    raise ValueError('Teacher episode terminated before the declared physical steps')
        finally:
            env.close()
        print(f"TRAIN teacher {record['episode_id']}: {record['slots']} physical steps collected",flush=True)
    arrays = {name: np.asarray(value) for name, value in collected.items()}
    arrays.update(episode_ids=np.asarray(identifiers), seeds=np.asarray([episode['seed'] for episode in selected], np.int64))
    _validate_arrays(arrays, identity)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix='t_', suffix='.tmp', delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays, format_version=np.int64(VERSION),
                identity_json=np.asarray(_json(identity)), cache_key=np.asarray(key),
                array_sha256_json=np.asarray(_json({name: _array_sha(value) for name, value in arrays.items()})))
            handle.flush(); os.fsync(handle.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            pass  # A concurrent producer won; validate its entire payload below.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    arrays, _, _ = load_teacher_dataset(target, identity, key)
    return _metadata(cache_path, arrays, identity, key)


def _sequences(starts, length):
    boundaries = np.r_[np.flatnonzero(starts), len(starts)]
    return [np.arange(begin, min(begin+length, end))
            for start, end in zip(boundaries[:-1], boundaries[1:])
            for begin in range(start, end, length)]


def _bc_losses(logits,masks,actions,powers,bounds,hybrid):
    if hybrid:raise ValueError('Only the declared categorical power policy is supported')
    if logits.shape[-1]!=41:raise ValueError('Teacher BC requires a 41-output actor')
    return nn.functional.cross_entropy(logits.masked_fill(~masks,-torch.inf).reshape(-1,41),
        actions.reshape(-1),reduction='none').reshape(actions.shape)



def pretrain_actor(system, cfg, seed):
    """Fit only actor parameters using independent Adam and truncated sequences.

    Windows never cross episode boundaries. Each window starts with zero hidden
    state, defining truncated BPTT rather than leaking a previous episode or an
    outdated hidden state across shuffled optimizer updates.
    """
    path = cfg.get('teacher_dataset_path')
    if not path:
        raise ValueError('teacher_pretrain requires a prepared teacher_dataset_path')
    arrays, identity, key = load_teacher_dataset(path)
    if identity['environment_config'] != _environment_config(cfg):
        raise ValueError('Teacher environment configuration differs from learner')
    epochs = _positive(cfg.get('teacher_pretrain_epochs', 10), 'teacher_pretrain_epochs')
    length = _positive(cfg.get('teacher_sequence_length', 64), 'teacher_sequence_length')
    batch_slots = _positive(cfg.get('teacher_batch_size', 128), 'teacher_batch_size')
    lr = float(cfg.get('teacher_pretrain_lr', 3e-4))
    max_norm = float(cfg.get('teacher_max_grad_norm', .5))
    if not np.isfinite([lr, max_norm]).all() or min(lr, max_norm) <= 0:
        raise ValueError('Teacher learning rate and gradient norm must be finite positive values')
    device = next(system.actor.parameters()).device
    local = np.asarray(system._local({'local': arrays['local']}), np.float32)
    tensors = {name: torch.as_tensor(value, device=device) for name, value in arrays.items()
               if name in ('masks', 'actions', 'powers', 'bounds')}
    tensors['local'] = torch.as_tensor(local, device=device)
    # Avoid float64 promotion in the supervised density objective.
    tensors['powers'] = tensors['powers'].float(); tensors['bounds'] = tensors['bounds'].float()
    sequences = _sequences(arrays['episode_start'], length)
    batch_windows = max(1, batch_slots//length)
    hybrid = bool(getattr(system, 'is_hybrid', False))
    rng = np.random.default_rng(int(seed))
    optimizer = torch.optim.Adam(system.actor.parameters(), lr=lr)
    old_mode = system.actor.training
    system.actor.train()

    def batches(order):
        for offset in range(0, len(order), batch_windows):
            selected = [sequences[index] for index in order[offset:offset+batch_windows]]
            width = max(map(len, selected))
            indices = np.zeros((width, len(selected)), np.int64)
            valid = np.zeros(indices.shape, bool)
            for column, sequence in enumerate(selected):
                indices[:len(sequence), column] = sequence
                valid[:len(sequence), column] = True
            yield torch.as_tensor(indices, device=device), torch.as_tensor(valid, device=device)

    def batch_loss(indices, valid):
        hidden = None
        numerator = tensors['local'].new_zeros(())
        count = 0
        for row, active in zip(indices, valid):
            logits, hidden = system.actor(tensors['local'][row], hidden)
            losses = _bc_losses(logits, tensors['masks'][row], tensors['actions'][row],
                tensors['powers'][row], tensors['bounds'][row], hybrid)
            numerator = numerator+losses[active].sum()
            count += int(active.sum())*losses.shape[-1]
        return numerator/count, count

    def evaluate():
        with torch.no_grad():
            total = 0.; count = 0
            for indices, valid in batches(np.arange(len(sequences))):
                loss, size = batch_loss(indices, valid)
                total += float(loss)*size; count += size
        return total/count

    initial = evaluate()
    history = []
    updates = 0
    try:
        for epoch in range(epochs):
            for indices, valid in batches(rng.permutation(len(sequences))):
                loss, _ = batch_loss(indices, valid)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(system.actor.parameters(), max_norm)
                optimizer.step(); updates += 1
            history.append(evaluate())
            print(f"BC {cfg.get('power_policy','discrete')} seed{seed}: epoch {epoch+1}/{epochs}, loss={history[-1]:.6f}",flush=True)
    finally:
        optimizer.zero_grad(set_to_none=True)
        system.actor.train(old_mode)
    return dict(enabled=True, dataset_path=str(Path(path).resolve()), cache_key=key,
        dataset_sha256=_file_sha(path), split='train', physical_steps=len(local),
        agent_samples=int(np.prod(arrays['actions'].shape)), episodes=arrays['episode_ids'].tolist(),
        epochs=epochs, sequence_length=length, minibatch_physical_slots=batch_slots,
        optimizer_steps=updates, learning_rate=lr, max_grad_norm=max_norm,
        initial_loss=initial, final_loss=history[-1], epoch_losses=history,
        actor_only=True, ppo_optimizer_states_untouched=True,
        hybrid_endpoint_target_epsilon=.001 if hybrid else None,
        objective='gate BCE + conditional ON Beta NLL' if hybrid else 'masked categorical cross entropy',
        recurrent_initialization='zero at each contiguous truncated sequence')
