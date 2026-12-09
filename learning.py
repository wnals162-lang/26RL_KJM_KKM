"""Project-owned Q learning and CTDE PPO; validation never supplies gradients.

All interaction budgets count simultaneous physical environment steps. Shared
Q learning stores one transition per agent, whereas PPO stores T-by-agent
actions and clips each agent's categorical likelihood separately.
"""
from __future__ import annotations
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Bernoulli, Categorical

class UnsupportedAlgorithmError(ValueError):
    """An explicitly bounded algorithm cannot represent the requested task."""

def _mlp(input_dim, hidden, output_dim=None):
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(input_dim, int(width)), nn.Tanh()])
        input_dim = int(width)
    if output_dim is not None:
        layers.append(nn.Linear(input_dim, output_dim))
    return (nn.Sequential(*layers), input_dim)

class QNetwork(nn.Module):

    def __init__(self, input_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        self.body, _ = _mlp(input_dim, hidden, n_actions)

    def forward(self, observations):
        return self.body(observations)

class SharedActor(nn.Module):
    """One local actor shared across agents; never accepts global state."""

    def __init__(self, local_dim, n_actions, hidden=(128, 128), recurrent=False, recurrent_size=64):
        super().__init__()
        self.encoder, width = _mlp(local_dim, hidden)
        self.recurrent = bool(recurrent)
        self.recurrent_size = int(recurrent_size)
        if self.recurrent:
            self.gru = nn.GRUCell(width, self.recurrent_size)
            width = self.recurrent_size
        self.head = nn.Linear(width, n_actions)

    def forward(self, local, hidden=None):
        features = self.encoder(local)
        next_hidden = None
        if self.recurrent:
            if hidden is None:
                hidden = features.new_zeros((*features.shape[:-1], self.recurrent_size))
            next_hidden = self.gru(features.reshape(-1, features.shape[-1]), hidden.reshape(-1, self.recurrent_size)).reshape(*features.shape[:-1], self.recurrent_size)
            features = next_hidden
        return (self.head(features), next_hidden)

def _beta_power_distribution(parameters, bounds):
    """Unimodal Beta in normalized power, with a state-dependent affine map.

    Likelihoods are densities in watts: log p(P)=log p(u)-log(upper-lower).
    Rollouts retain u and their original bounds, avoiding inverse-map rounding
    and using the same support in recurrent PPO minibatches.
    """
    if parameters.shape[-1] != 2:
        raise ValueError('A continuous Beta actor must have exactly two outputs')
    bounds = torch.as_tensor(bounds, device=parameters.device, dtype=parameters.dtype)
    if bounds.shape != parameters.shape or not torch.isfinite(bounds).all().item():
        raise ValueError('Continuous power_bounds must match the actor shape (...,N,2) and be finite')
    width = bounds[..., 1] - bounds[..., 0]
    if not (width > 0).all().item():
        raise ValueError('Continuous power bounds must have strictly positive width')
    concentration = nn.functional.softplus(parameters) + 1.0
    return (Beta(concentration[..., 0], concentration[..., 1]), width)

def _hybrid_power_distribution(parameters, bounds):
    if parameters.shape[-1] != 3:
        raise ValueError('Hybrid power actor requires three outputs')
    gate = Bernoulli(logits=parameters[..., 0])
    density, width = _beta_power_distribution(parameters[..., 1:], bounds)
    if torch.any(torch.as_tensor(bounds, device=parameters.device)[..., 0] != 0):
        raise ValueError('Exact-OFF hybrid policy requires a physical interval starting at zero')
    return (gate, density, width)

def _hybrid_log_probability(gate, density, width, on, unit):
    return gate.log_prob(on) + torch.where(on.bool(), density.log_prob(unit) - width.log(), torch.zeros_like(on))

def _hybrid_entropies(gate, density, width):
    unit = (gate.entropy() + gate.probs * density.entropy()).mean()
    physical = (gate.entropy() + gate.probs * (density.entropy() + width.log())).mean()
    return (unit, physical)

class PopArtCritic(nn.Module):
    """TRAIN-only pooled moments with output-preserving final-layer rescaling."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer('mean', torch.zeros((), dtype=torch.float64))
        self.register_buffer('variance', torch.ones((), dtype=torch.float64))
        self.register_buffer('count', torch.zeros((), dtype=torch.float64))

    def std(self):
        return self.variance.clamp_min(1.0).sqrt()

    def forward(self, features):
        output = self.base(features)
        return output * self.std().to(output) + self.mean.to(output)

    def normalize(self, value):
        return (value - self.mean.to(value)) / self.std().to(value)

    @torch.no_grad()
    def update_moments(self, returns, optimizer):
        values = torch.as_tensor(returns, device=self.mean.device, dtype=torch.float64).reshape(-1)
        if not len(values) or not torch.isfinite(values).all():
            raise ValueError('PopArt requires finite TRAIN returns')
        old_mean = self.mean.clone()
        old_std = self.std().clone()
        batch_mean = values.mean()
        batch_var = values.var(unbiased=False)
        n = values.numel()
        if self.count.item() == 0:
            new_mean, new_var = (batch_mean, batch_var)
        else:
            total = self.count + n
            delta = batch_mean - self.mean
            new_mean = self.mean + delta * n / total
            new_var = (self.variance * self.count + batch_var * n + delta.square() * self.count * n / total) / total
        self.mean.copy_(new_mean)
        self.variance.copy_(new_var.clamp_min(0.0001))
        self.count.add_(n)
        head = [layer for layer in self.base.modules() if isinstance(layer, nn.Linear)][-1]
        ratio = (old_std / self.std()).to(head.weight)
        head.weight.mul_(ratio)
        head.bias.copy_((old_std.to(head.bias) * head.bias + old_mean.to(head.bias) - self.mean.to(head.bias)) / self.std().to(head.bias))
        for parameter in (head.weight, head.bias):
            state = optimizer.state.get(parameter, {})
            if 'exp_avg' in state:
                state['exp_avg'].mul_(ratio)
            if 'exp_avg_sq' in state:
                state['exp_avg_sq'].mul_(ratio.square())
            if 'max_exp_avg_sq' in state:
                state['max_exp_avg_sq'].mul_(ratio.square())

def _primaldual_options(config):
    enabled = config.get('primaldual_learning', False)
    if not isinstance(enabled, bool):
        raise ValueError('primaldual_learning must be boolean')
    if not enabled:
        return None
    options = dict(lr=config.get('primaldual_lr', 0.5), maximum=config.get('primaldual_max', 20.0))
    for key, value in options.items():
        if isinstance(value, bool):
            raise ValueError(f'primaldual {key} must be finite and positive')
        try:
            options[key] = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f'primaldual {key} must be finite and positive') from error
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f'primaldual {key} must be finite and positive')
    for key, value in (('initial', config.get('primaldual_initial', [0.2] * 8)), ('tolerances', config.get('primaldual_tolerances', [0.001] * 7 + [0.005]))):
        array = np.asarray(value, dtype=np.float64)
        if array.shape != (8,) or not np.isfinite(array).all() or (array < 0).any():
            raise ValueError(f'primaldual {key} must contain eight finite nonnegative numbers')
        if key == 'initial' and (array > options['maximum']).any():
            raise ValueError('primaldual initial multipliers exceed primaldual_max')
        options[key] = array.copy()
    return options

def _constraint_costs(info):
    costs = np.asarray(info.get('constraint_costs'), dtype=np.float64)
    if costs.shape != (8,) or not np.isfinite(costs).all() or (costs < 0).any():
        raise ValueError('primaldual_learning requires eight finite nonnegative info constraint_costs')
    return costs.copy()

class CentralCritic(nn.Module):

    def __init__(self, global_dim, n_agents, hidden=(128, 128)):
        super().__init__()
        self.body, _ = _mlp(global_dim, hidden, n_agents)

    def forward(self, global_state):
        return self.body(global_state)

def _ppo_optimization_options(config):
    """Explicit opt-in stability settings; absent keys retain the base behavior."""
    options = dict(ppo_value_loss=config.get('ppo_value_loss', 'mse'), ppo_huber_delta=config.get('ppo_huber_delta', 1.0), ppo_clip_value_loss=config.get('ppo_clip_value_loss', False), ppo_value_clip_epsilon=config.get('ppo_value_clip_epsilon', 0.2), ppo_orthogonal_init=config.get('ppo_orthogonal_init', False), ppo_actor_head_gain=config.get('ppo_actor_head_gain', 0.01))
    if options['ppo_value_loss'] not in ('mse', 'huber'):
        raise ValueError('ppo_value_loss must be mse or huber')
    for key in ('ppo_clip_value_loss', 'ppo_orthogonal_init'):
        if not isinstance(options[key], bool):
            raise ValueError(f'{key} must be boolean')
    for key in ('ppo_huber_delta', 'ppo_value_clip_epsilon', 'ppo_actor_head_gain'):
        try:
            if isinstance(options[key], bool):
                raise ValueError('boolean is not a numeric optimization setting')
            options[key] = float(options[key])
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f'{key} must be finite and positive') from error
        if not np.isfinite(options[key]) or options[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    return options

def _ppo_refinement_options(config):
    """Optional optimizer/schedule controls; old configurations stay constant."""
    base_lr = float(config.get('learning_rate', 0.0003))
    base_clip = float(config.get('max_grad_norm', 0.5))
    options = dict(ppo_separate_optimizers=config.get('ppo_separate_optimizers', False), ppo_lr_schedule=config.get('ppo_lr_schedule', 'constant'), ppo_lr_final_fraction=config.get('ppo_lr_final_fraction', 0.1), ppo_entropy_schedule=config.get('ppo_entropy_schedule', 'constant'), ppo_entropy_final_coef=config.get('ppo_entropy_final_coef', 0.0), ppo_target_kl=config.get('ppo_target_kl'), ppo_kl_stop_factor=config.get('ppo_kl_stop_factor', 1.5))
    for key, fallback in (('ppo_actor_learning_rate', base_lr), ('ppo_critic_learning_rate', base_lr), ('ppo_actor_max_grad_norm', base_clip), ('ppo_critic_max_grad_norm', base_clip)):
        value = config.get(key)
        options[key] = fallback if value is None else value
    if not isinstance(options['ppo_separate_optimizers'], bool):
        raise ValueError('ppo_separate_optimizers must be boolean')
    for key in ('ppo_lr_schedule', 'ppo_entropy_schedule'):
        if options[key] not in ('constant', 'linear'):
            raise ValueError(f'{key} must be constant or linear')
    positive = ('ppo_actor_learning_rate', 'ppo_critic_learning_rate', 'ppo_actor_max_grad_norm', 'ppo_critic_max_grad_norm', 'ppo_kl_stop_factor')
    for key in (*positive, 'ppo_lr_final_fraction', 'ppo_entropy_final_coef'):
        try:
            if isinstance(options[key], bool):
                raise ValueError('boolean is not a numeric setting')
            options[key] = float(options[key])
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f'{key} must be a finite numeric setting') from error
        if not np.isfinite(options[key]):
            raise ValueError(f'{key} must be finite')
    if any((options[key] <= 0 for key in positive)):
        raise ValueError('Actor/critic learning rates, gradient caps and KL factor must be positive')
    if not 0 <= options['ppo_lr_final_fraction'] <= 1 or options['ppo_entropy_final_coef'] < 0:
        raise ValueError('LR final fraction must lie in [0,1]; final entropy coefficient must be nonnegative')
    target = options['ppo_target_kl']
    if target is not None:
        if isinstance(target, bool):
            raise ValueError('ppo_target_kl must be positive or None')
        try:
            target = float(target)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError('ppo_target_kl must be positive or None') from error
        if not np.isfinite(target) or target <= 0:
            raise ValueError('ppo_target_kl must be finite and positive')
        options['ppo_target_kl'] = target
    if not options['ppo_separate_optimizers']:
        if options['ppo_actor_learning_rate'] != base_lr or options['ppo_critic_learning_rate'] != base_lr or options['ppo_actor_max_grad_norm'] != base_clip or (options['ppo_critic_max_grad_norm'] != base_clip):
            raise ValueError('Distinct actor/critic learning rates or gradient caps require ppo_separate_optimizers=True')
    return options

def _uses_ppo_refinement(options):
    return bool(options['ppo_separate_optimizers'] or options['ppo_lr_schedule'] == 'linear' or options['ppo_entropy_schedule'] == 'linear' or (options['ppo_target_kl'] is not None))

def _initialize_ppo(actor, critic, options):
    """Initialize new training weights only; checkpoint loading stays exact."""
    if not options['ppo_orthogonal_init']:
        return
    with torch.no_grad():
        for network in (actor, critic):
            for layer in network.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=np.sqrt(2.0))
                    nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(actor.head.weight, gain=options['ppo_actor_head_gain'])
        critic_output = [layer for layer in critic.modules() if isinstance(layer, nn.Linear)][-1]
        nn.init.orthogonal_(critic_output.weight, gain=1.0)
        if actor.recurrent:
            for parameter_name, parameter in actor.gru.named_parameters():
                if 'weight' in parameter_name:
                    for gate in parameter.chunk(3, dim=0):
                        nn.init.orthogonal_(gate, gain=1.0)
                elif 'bias' in parameter_name:
                    nn.init.zeros_(parameter)

def _ppo_value_loss(values, returns, old_values, config):
    """Elementwise conservative PPO critic objective, with frozen rollout data.

    Optional Huber is the standard 0.5*error**2 inside delta and linear outside;
    MSE retains the squared-error scale. Optional value clipping takes the larger
    loss against the unclipped and rollout-old-value-clipped predictions.
    """
    options = _ppo_optimization_options(config)
    if values.shape != returns.shape:
        raise ValueError('PPO values and returns must have identical shapes')
    target = returns.detach()

    def losses(prediction):
        if options['ppo_value_loss'] == 'huber':
            return nn.functional.huber_loss(prediction, target, reduction='none', delta=options['ppo_huber_delta'])
        return (prediction - target).square()
    raw = losses(values)
    loss = raw
    clip_fraction = values.new_zeros(())
    if options['ppo_clip_value_loss']:
        if old_values is None or old_values.shape != values.shape:
            raise ValueError('Clipped PPO value loss requires matching rollout-old values')
        old = old_values.detach()
        epsilon = options['ppo_value_clip_epsilon']
        clipped = old + (values - old).clamp(-epsilon, epsilon)
        loss = torch.maximum(raw, losses(clipped))
        clip_fraction = ((values - old).abs() > epsilon).float().mean()
    with torch.no_grad():
        debug = dict(value_loss_unclipped=float(raw.mean().item()), value_clip_fraction=float(clip_fraction.item()), value_error_abs_mean=float((values - target).abs().mean().item()))
    return (loss.mean(), debug)

def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value

def _device(config):
    requested = config.get('device', 'cpu')
    if requested == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if str(requested).startswith('cuda') and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA requested but unavailable')
    return torch.device(requested)

def _seed(seed, config):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(config.get('torch_threads', 1)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _reset(env, seed):
    result = env.reset(seed=seed)
    return _observation(result[0] if isinstance(result, tuple) else result)

def _observation(observation, terminal=False):
    local = np.asarray(observation['local'], dtype=np.float32)
    global_state = np.asarray(observation['global'], dtype=np.float32).reshape(-1)
    mask = np.asarray(observation['action_mask'], dtype=bool).copy()
    if local.ndim != 2 or mask.ndim != 2 or local.shape[0] != mask.shape[0]:
        raise ValueError('Require local(N,D), global(DG), action_mask(N,A)')
    if not np.isfinite(local).all() or not np.isfinite(global_state).all():
        raise ValueError('Observation contains nonfinite values')
    invalid = ~mask.any(axis=-1)
    if invalid.any():
        if not terminal:
            raise ValueError('Each active agent must have at least one available action')
        mask[invalid] = True
    result = dict(local=local.copy(), **{'global': global_state.copy()}, action_mask=mask)
    if 'power_bounds' in observation:
        bounds = np.asarray(observation['power_bounds'], dtype=np.float64)
        if bounds.shape != (local.shape[0], 2) or not np.isfinite(bounds).all() or (not (bounds[:, 1] > bounds[:, 0]).all()):
            raise ValueError('power_bounds must be finite (N,2) intervals with positive width')
        result['power_bounds'] = bounds.copy()
    return result

def _close(env):
    if hasattr(env, 'close'):
        env.close()

def _central_reward(rewards, info):
    return float(info.get('central_reward', np.asarray(rewards, dtype=float).mean()))

def _learning_rewards(rewards, info, config, n_agents):
    mode = config.get('sharing_reward', config.get('multiagent_reward', 'shared'))
    if mode in {'local', 'local_credit'}:
        return np.asarray(rewards, dtype=np.float32).reshape(n_agents)
    if mode not in {'shared', 'team', 'central'}:
        raise ValueError('sharing_reward must be shared or local')
    return np.full(n_agents, _central_reward(rewards, info), dtype=np.float32)

def _features(local, use_agent_id):
    if not use_agent_id:
        return local
    n_agents = local.shape[-2]
    ids = np.broadcast_to(np.eye(n_agents, dtype=np.float32), (*local.shape[:-2], n_agents, n_agents))
    return np.concatenate([local, ids], axis=-1)

def _canonical_algorithm(name):
    name = str(name).lower().replace('-', '_')
    name = {'dqn': 'shared_dqn', 'ddqn': 'shared_ddqn'}.get(name, name)
    if name not in {'shared_dqn', 'shared_ddqn', 'mappo'}:
        raise ValueError('Supported algorithms: shared_dqn, shared_ddqn, mappo')
    return name

class _Replay:

    def __init__(self, capacity, feature_dim, mask_shape, seed):
        self.capacity = int(capacity)
        if self.capacity < 1:
            raise ValueError('replay_buffer_size must be positive')
        self.observations = np.empty((self.capacity, feature_dim), dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.terminated = np.empty(self.capacity, dtype=bool)
        self.truncated = np.empty(self.capacity, dtype=bool)
        self.next_masks = np.empty((self.capacity, *mask_shape), dtype=bool)
        self.size, self.position = (0, 0)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, observation, action, reward, next_observation, terminated, truncated, next_mask):
        index = self.position
        self.observations[index] = observation
        self.next_observations[index] = next_observation
        self.actions[index], self.rewards[index] = (action, reward)
        self.terminated[index], self.truncated[index] = (terminated, truncated)
        self.next_masks[index] = next_mask
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        indices = self.rng.choice(self.size, int(batch_size), replace=False)
        return {key: torch.as_tensor(getattr(self, key)[indices], device=device) for key in ('observations', 'next_observations', 'actions', 'rewards', 'terminated', 'truncated', 'next_masks')}

class Policy:
    """Deterministic inference with explicit per-episode recurrent reset."""

    def __init__(self, metadata, network=None, actor=None, critic=None, device='cpu'):
        self.metadata = metadata
        self.algorithm = metadata['algorithm']
        self.device = torch.device(device)
        self.network, self.actor, self.critic = (network, actor, critic)
        self.hidden = None
        self.n_agents, self.n_actions = (metadata['n_agents'], metadata['n_actions'])
        self.use_agent_id = metadata['use_agent_id']
        self.is_hybrid = metadata.get('power_policy') == 'hybrid_beta'
        self.is_continuous = metadata.get('power_policy', 'categorical') in ('continuous_beta', 'hybrid_beta')
        self._joint_table = None

    def reset(self):
        self.hidden = None

    def _check(self, observation):
        observation = _observation(observation)
        if observation['local'].shape != (self.n_agents, self.metadata['local_dim']) or observation['global'].shape != (self.metadata['global_dim'],) or observation['action_mask'].shape != (self.n_agents, self.n_actions):
            raise ValueError('Policy observation/action dimensions differ from checkpoint metadata')
        if self.is_continuous and 'power_bounds' not in observation:
            raise ValueError('Continuous policy requires causal power_bounds in its observation')
        return observation

    @torch.no_grad()
    def __call__(self, observation):
        observation = self._check(observation)
        mask = observation['action_mask']
        if self.actor is not None:
            local = _features(observation['local'], self.use_agent_id)
            logits, self.hidden = self.actor(torch.as_tensor(local, device=self.device), self.hidden)
            if self.is_hybrid:
                gate, density, _ = _hybrid_power_distribution(logits, observation['power_bounds'])
                on = (gate.probs >= 0.5).cpu().numpy()
                unit = density.mean.cpu().numpy().astype(np.float64)
                bounds = observation['power_bounds']
                return np.where(on, bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0]), 0.0)
            if self.is_continuous:
                distribution, _ = _beta_power_distribution(logits, observation['power_bounds'])
                unit = distribution.mean.cpu().numpy().astype(np.float64)
                bounds = observation['power_bounds']
                return bounds[:, 0] + unit * (bounds[:, 1] - bounds[:, 0])
            return logits.masked_fill(~torch.as_tensor(mask, device=self.device), -torch.inf).argmax(-1).cpu().numpy()
        local = _features(observation['local'], self.use_agent_id)
        values = self.network(torch.as_tensor(local, device=self.device))
        return values.masked_fill(~torch.as_tensor(mask, device=self.device), -torch.inf).argmax(-1).cpu().numpy()

class _QSystem:

    def __init__(self, metadata, config, seed, device):
        self.metadata, self.config, self.device = (metadata, config, device)
        self.central = False
        self.double = 'ddqn' in metadata['algorithm']
        self.n_agents, self.n_actions = (metadata['n_agents'], metadata['n_actions'])
        self.use_agent_id = metadata['use_agent_id']
        network_class = QNetwork
        self.online = network_class(metadata['input_dim'], metadata['output_dim'], metadata['hidden_sizes']).to(device)
        self.target = deepcopy(self.online).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=float(config.get('learning_rate', 0.0003)))
        self.replay = _Replay(config.get('replay_buffer_size', 50000), metadata['input_dim'], (self.n_actions,), seed)
        self.rng = np.random.default_rng(seed)
        self.policy = Policy(metadata, network=self.online, device=device)
        self.updates, self.transitions = (0, 0)
        self.optimizer_steps = 0

    def epsilon(self, step):
        fraction = min(float(step) / max(1, int(self.config.get('epsilon_decay_steps', 100000))), 1.0)
        return float(self.config.get('epsilon_start', 1.0)) + (float(self.config.get('epsilon_end', 0.05)) - float(self.config.get('epsilon_start', 1.0))) * fraction

    def act(self, observation, epsilon):
        actions = self.policy(observation)
        for agent in range(self.n_agents):
            if self.rng.random() < epsilon:
                actions[agent] = self.rng.choice(np.flatnonzero(observation['action_mask'][agent]))
        return actions

    def store(self, observation, actions, rewards, next_observation, terminated, truncated, info):
        local = _features(observation['local'], self.use_agent_id)
        next_local = _features(next_observation['local'], self.use_agent_id)
        rewards = _learning_rewards(rewards, info, self.config, self.n_agents)
        for agent in range(self.n_agents):
            self.replay.add(local[agent], actions[agent], rewards[agent], next_local[agent], terminated, truncated, next_observation['action_mask'][agent])
        self.transitions += self.n_agents

    def update(self):
        batch = self.replay.sample(self.config.get('batch_size', 128), self.device)
        values = self.online(batch['observations']).gather(-1, batch['actions'].unsqueeze(-1)).squeeze(-1)
        masks = batch['next_masks']
        with torch.no_grad():
            target_values = self.target(batch['next_observations']).masked_fill(~masks, -torch.inf)
            if self.double:
                chosen = self.online(batch['next_observations']).masked_fill(~masks, -torch.inf).argmax(-1, keepdim=True)
                bootstrap = target_values.gather(-1, chosen).squeeze(-1)
            else:
                bootstrap = target_values.max(-1).values
            bootstrap = torch.where(batch['terminated'], torch.zeros_like(bootstrap), bootstrap)
            targets = batch['rewards'] + float(self.config.get('gamma', 0.99)) * bootstrap
        loss = nn.functional.smooth_l1_loss(values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.online.parameters(), float(self.config.get('max_grad_norm', 10.0)))
        self.optimizer.step()
        self.updates += 1
        self.optimizer_steps += 1
        return dict(loss=float(loss.item()), q_mean=float(values.detach().mean().item()), target_mean=float(targets.mean().item()), gradient_norm=float(norm))

def generalized_advantages(rewards, values, next_values, terminated, truncated, gamma=0.99, gae_lambda=0.95):
    """Per-agent GAE bootstraps actual truncation states but stops at reset."""
    rewards, values, next_values = [np.asarray(x, dtype=np.float64) for x in (rewards, values, next_values)]
    advantages = np.empty_like(rewards)
    following = np.zeros(rewards.shape[1:], dtype=np.float64)
    for step in range(len(rewards) - 1, -1, -1):
        delta = rewards[step] + gamma * (not terminated[step]) * next_values[step] - values[step]
        following = delta + gamma * gae_lambda * (not (terminated[step] or truncated[step])) * following
        advantages[step] = following
    return (advantages.astype(np.float32), (advantages + values).astype(np.float32))

class _PPOSystem:

    def __init__(self, metadata, config, seed, device):
        self.metadata, self.config, self.device = (metadata, config, device)
        self.is_hybrid = metadata.get('power_policy') == 'hybrid_beta'
        self.is_continuous = metadata.get('power_policy', 'categorical') in ('continuous_beta', 'hybrid_beta')
        self.actor = SharedActor(metadata['actor_input_dim'], metadata.get('actor_output_dim', metadata['n_actions']), metadata['hidden_sizes'], metadata['actor_recurrent'], metadata['recurrent_size']).to(device)
        self.central_critic = metadata['centralized_critic']
        self.critic = CentralCritic(metadata['global_dim'], metadata['n_agents'], metadata['hidden_sizes']).to(device)
        if config.get('ppo_value_normalization', False):
            self.critic = PopArtCritic(self.critic).to(device)
        self.ppo_options = _ppo_optimization_options(config)
        _initialize_ppo(self.actor, self.critic, self.ppo_options)
        self.refinement = _ppo_refinement_options(config)
        self.separate_optimizers = self.refinement['ppo_separate_optimizers']
        if self.separate_optimizers:
            self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.refinement['ppo_actor_learning_rate'])
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.refinement['ppo_critic_learning_rate'])
            self.optimizer = None
        else:
            self.optimizer = torch.optim.Adam(list(self.actor.parameters()) + list(self.critic.parameters()), lr=float(config.get('learning_rate', 0.0003)))
            self.actor_optimizer = self.critic_optimizer = self.optimizer
        self.rng, self.hidden = (np.random.default_rng(seed), None)
        self.updates, self.optimizer_steps = (0, 0)
        self.actor_optimizer_steps = self.critic_optimizer_steps = 0
        self.kl_early_stop_count = 0
        self.training_progress = 0.0
        self.initial_entropy_coef = float(config.get('entropy_coef', 0.01))
        if not np.isfinite(self.initial_entropy_coef) or self.initial_entropy_coef < 0:
            raise ValueError('entropy_coef must be finite and nonnegative')
        self.primaldual = _primaldual_options(config)
        self.multipliers = None if self.primaldual is None else self.primaldual['initial'].copy()
        self.dual_updates = 0
        self.last_mean_costs = np.zeros(8, np.float64)
        self.last_rollout_multipliers = None if self.multipliers is None else self.multipliers.copy()
        if self.primaldual is not None:
            self.metadata['primaldual_state'] = self.primaldual_state()
        self.set_training_progress(0, 1)

    def reset(self):
        self.hidden = None

    def set_training_progress(self, physical_step, total_steps):
        """Schedules are indexed by physical interactions, never TEST feedback."""
        if not np.isfinite(physical_step) or not np.isfinite(total_steps) or total_steps <= 0 or (physical_step < 0):
            raise ValueError('Training schedule requires nonnegative steps and a positive total budget')
        self.training_progress = float(np.clip(physical_step / total_steps, 0.0, 1.0))
        factor = 1 - self.training_progress * (1 - self.refinement['ppo_lr_final_fraction']) if self.refinement['ppo_lr_schedule'] == 'linear' else 1.0
        for optimizer, key in ((self.actor_optimizer, 'ppo_actor_learning_rate'), (self.critic_optimizer, 'ppo_critic_learning_rate')):
            for group in optimizer.param_groups:
                group['lr'] = self.refinement[key] * factor
        self.entropy_coef = self.initial_entropy_coef + self.training_progress * (self.refinement['ppo_entropy_final_coef'] - self.initial_entropy_coef) if self.refinement['ppo_entropy_schedule'] == 'linear' else self.initial_entropy_coef

    def training_state(self):
        state = dict(training_progress=self.training_progress, actor_learning_rate=float(self.actor_optimizer.param_groups[0]['lr']), critic_learning_rate=float(self.critic_optimizer.param_groups[0]['lr']), entropy_coef=float(self.entropy_coef), kl_early_stop_count=self.kl_early_stop_count, actor_optimizer_steps=self.actor_optimizer_steps, critic_optimizer_steps=self.critic_optimizer_steps, optimizer_steps=self.optimizer_steps, optimizer_mode='separate_actor_critic' if self.separate_optimizers else 'shared')
        if self.primaldual is not None:
            state['primaldual_state'] = self.primaldual_state()
        return state

    def primaldual_state(self):
        if self.primaldual is None:
            return None
        return dict(multipliers=self.multipliers.tolist(), updates=self.dual_updates, last_rollout_multipliers=self.last_rollout_multipliers.tolist(), last_mean_costs=self.last_mean_costs.tolist(), tolerances=self.primaldual['tolerances'].tolist(), lr=self.primaldual['lr'], maximum=self.primaldual['maximum'], cost_units='unscaled environment constraint_costs', update_rule='clip(lambda + lr * (TRAIN rollout mean cost - tolerance), 0, maximum)', evaluation_adapts_multipliers=False)

    def _local(self, observation):
        return _features(observation['local'], self.metadata['use_agent_id'])

    @torch.no_grad()
    def value(self, observation):
        features = observation['global'] if self.central_critic else self._local(observation)
        return self.critic(torch.as_tensor(features, device=self.device)).cpu().numpy()

    @torch.no_grad()
    def act(self, observation):
        initial_hidden = np.zeros((self.metadata['n_agents'], self.metadata['recurrent_size']), np.float32) if self.hidden is None else self.hidden.cpu().numpy().copy()
        logits, self.hidden = self.actor(torch.as_tensor(self._local(observation), device=self.device), self.hidden)
        if self.is_hybrid:
            gate, density, width = _hybrid_power_distribution(logits, observation['power_bounds'])
            on = gate.sample()
            unit = density.sample()
            self.last_gate_action = on.cpu().numpy().copy()
            self.last_unit_action = unit.cpu().numpy().copy()
            bounds = observation['power_bounds']
            mapped = bounds[:, 0] + self.last_unit_action.astype(np.float64) * (bounds[:, 1] - bounds[:, 0])
            powers = np.where(self.last_gate_action.astype(bool), mapped, 0.0)
            return (powers, _hybrid_log_probability(gate, density, width, on, unit).cpu().numpy(), self.value(observation), initial_hidden)
        if self.is_continuous:
            distribution, width = _beta_power_distribution(logits, observation['power_bounds'])
            unit = distribution.sample()
            self.last_unit_action = unit.cpu().numpy().copy()
            bounds = observation['power_bounds']
            actions = bounds[:, 0] + self.last_unit_action.astype(np.float64) * (bounds[:, 1] - bounds[:, 0])
            logp = distribution.log_prob(unit) - width.log()
            return (actions, logp.cpu().numpy(), self.value(observation), initial_hidden)
        mask = torch.as_tensor(observation['action_mask'], device=self.device)
        distribution = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
        actions = distribution.sample()
        return (actions.cpu().numpy(), distribution.log_prob(actions).cpu().numpy(), self.value(observation), initial_hidden)

    def _optimize(self, logits, values, indices, tensors):
        if self.is_hybrid:
            gate, distribution, width = _hybrid_power_distribution(logits, tensors['bounds'][indices])
            log_probability = _hybrid_log_probability(gate, distribution, width, tensors['gate_actions'][indices], tensors['unit_actions'][indices])
            unit_entropy, physical_entropy = _hybrid_entropies(gate, distribution, width)
            entropy = unit_entropy
        elif self.is_continuous:
            distribution, width = _beta_power_distribution(logits, tensors['bounds'][indices])
            log_probability = distribution.log_prob(tensors['unit_actions'][indices]) - width.log()
            unit_entropy = distribution.entropy().mean()
            entropy = (distribution.entropy() + width.log()).mean()
        else:
            mask = tensors['masks'][indices]
            distribution = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
            log_probability = distribution.log_prob(tensors['actions'][indices])
            entropy = distribution.entropy().mean()
        log_ratio = log_probability - tensors['old_logp'][indices]
        ratio = log_ratio.exp()
        advantage = tensors['advantages'][indices]
        clip = float(self.config.get('clip_epsilon', 0.2))
        policy_loss = -torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage).mean()
        if isinstance(self.critic, PopArtCritic):
            value_loss, value_debug = _ppo_value_loss(self.critic.normalize(values), self.critic.normalize(tensors['returns'][indices]), self.critic.normalize(tensors['values'][indices]), self.ppo_options)
            value_debug.update(value_error_raw_abs_mean=float((values - tensors['returns'][indices]).abs().mean().detach()), value_normalization_std=float(self.critic.std()))
        else:
            value_loss, value_debug = _ppo_value_loss(values, tensors['returns'][indices], tensors['values'][indices], self.ppo_options)
        loss = policy_loss + float(self.config.get('value_coef', 0.5)) * value_loss - self.entropy_coef * entropy
        with torch.no_grad():
            kl = (ratio - 1 - log_ratio).mean()
            fraction = ((ratio - 1).abs() > clip).float().mean()
        target = self.refinement['ppo_target_kl']
        stop = target is not None and (not torch.isfinite(kl).item() or kl.item() > target * self.refinement['ppo_kl_stop_factor'])
        debug = dict(loss=float(loss.item()), policy_loss=float(policy_loss.item()), value_loss=float(value_loss.item()), entropy=float(entropy.item()), approx_kl=float(kl.item()), clip_fraction=float(fraction.item()), gradient_norm=0.0, actor_gradient_norm=0.0, critic_gradient_norm=0.0, actor_step_applied=0.0, critic_step_applied=0.0, kl_early_stop=float(stop), **value_debug)
        if self.is_continuous:
            debug['unit_entropy'] = float(unit_entropy.item())
        if self.is_hybrid:
            debug['physical_entropy'] = float(physical_entropy.item())
        if stop:
            self.kl_early_stop_count += 1
            return debug
        if self.separate_optimizers:
            self.actor_optimizer.zero_grad(set_to_none=True)
            self.critic_optimizer.zero_grad(set_to_none=True)
        else:
            self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.separate_optimizers:
            actor_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.refinement['ppo_actor_max_grad_norm'])
            critic_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), self.refinement['ppo_critic_max_grad_norm'])
            norm = float(np.hypot(float(actor_norm), float(critic_norm)))
            self.actor_optimizer.step()
            self.critic_optimizer.step()
            self.optimizer_steps += 2
        else:
            actor_norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in self.actor.parameters() if p.grad is not None]))
            critic_norm = torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in self.critic.parameters() if p.grad is not None]))
            norm = nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), float(self.config.get('max_grad_norm', 0.5)))
            self.optimizer.step()
            self.optimizer_steps += 1
        self.actor_optimizer_steps += 1
        self.critic_optimizer_steps += 1
        debug.update(gradient_norm=float(norm), actor_gradient_norm=float(actor_norm), critic_gradient_norm=float(critic_norm), actor_step_applied=1.0, critic_step_applied=1.0)
        return debug

    def update(self, transitions):
        if not transitions:
            return {}
        arrays = {key: np.asarray([item[key] for item in transitions]) for key in transitions[0]}
        if self.primaldual is not None:
            costs = np.asarray(arrays.get('constraint_costs'), dtype=np.float64)
            if costs.shape != (len(transitions), 8) or not np.isfinite(costs).all() or (costs < 0).any():
                raise ValueError('Every primal-dual rollout transition requires eight nonnegative costs')
            self.last_rollout_multipliers = self.multipliers.copy()
            penalties = costs @ self.last_rollout_multipliers
            arrays['rewards'] = arrays['rewards'] - penalties[:, None]
        advantages, returns = generalized_advantages(arrays['rewards'], arrays['values'], arrays['next_values'], arrays['terminated'], arrays['truncated'], float(self.config.get('gamma', 0.99)), float(self.config.get('gae_lambda', 0.95)))
        arrays['advantages'] = (advantages - advantages.mean()) / (advantages.std() + 1e-08)
        arrays['returns'] = returns
        if isinstance(self.critic, PopArtCritic):
            self.critic.update_moments(returns, self.critic_optimizer)
        tensors = {key: torch.as_tensor(value, device=self.device) for key, value in arrays.items()}
        size = len(transitions)
        metrics = []
        stop = False
        if self.metadata['actor_recurrent']:
            length = max(1, int(self.config.get('sequence_length', 16)))
            chunks = [np.arange(start, min(start + length, size)) for start in range(0, size, length)]
        else:
            chunks = None
        for _ in range(int(self.config.get('update_epochs', 4))):
            if chunks is not None:
                order = self.rng.permutation(len(chunks))
                if self.config.get('ppo_recurrent_batching', False):
                    per_batch = max(1, int(self.config.get('minibatch_size', 128)) // length)
                    batches = [[chunks[index] for index in order[start:start + per_batch]] for start in range(0, len(order), per_batch)]
                else:
                    batches = [chunks[index] for index in order]
            else:
                order = self.rng.permutation(size)
                batch_size = max(1, int(self.config.get('minibatch_size', 64)))
                batches = [order[start:start + batch_size] for start in range(0, size, batch_size)]
            for batch in batches:
                if chunks is not None and self.config.get('ppo_recurrent_batching', False):
                    outputs = []
                    for sequence in batch:
                        hidden = tensors['hidden'][sequence[0]].detach()
                        sequence_logits = []
                        for index in sequence:
                            hidden = hidden * (~tensors['episode_start'][index]).to(hidden.dtype)
                            step_logits, hidden = self.actor(tensors['local'][index], hidden)
                            sequence_logits.append(step_logits)
                        outputs.append(torch.stack(sequence_logits))
                    logits = torch.cat(outputs, dim=0)
                    indices = torch.as_tensor(np.concatenate(batch), device=self.device)
                else:
                    indices = torch.as_tensor(batch, device=self.device)
                if chunks is not None and (not self.config.get('ppo_recurrent_batching', False)):
                    hidden = tensors['hidden'][batch[0]].detach()
                    logits = []
                    for index in batch:
                        hidden = hidden * (~tensors['episode_start'][index]).to(hidden.dtype)
                        step_logits, hidden = self.actor(tensors['local'][index], hidden)
                        logits.append(step_logits)
                    logits = torch.stack(logits)
                elif chunks is None:
                    logits, _ = self.actor(tensors['local'][indices])
                values = self.critic(tensors['global'][indices] if self.central_critic else tensors['local'][indices])
                result = self._optimize(logits, values, indices, tensors)
                metrics.append(result)
                if result['kl_early_stop']:
                    stop = True
                    break
            if stop:
                break
        self.updates += 1
        if self.primaldual is not None:
            self.last_mean_costs = costs.mean(axis=0)
            self.multipliers = np.clip(self.multipliers + self.primaldual['lr'] * (self.last_mean_costs - self.primaldual['tolerances']), 0.0, self.primaldual['maximum'])
            self.dual_updates += 1
            self.metadata['primaldual_state'] = self.primaldual_state()
        if not metrics:
            return {}
        result = {key: float(np.mean([item[key] for item in metrics])) for key in metrics[0]}
        result.update(kl_early_stop=float(stop), kl_early_stop_count=self.kl_early_stop_count, actor_learning_rate=float(self.actor_optimizer.param_groups[0]['lr']), critic_learning_rate=float(self.critic_optimizer.param_groups[0]['lr']), entropy_coef=float(self.entropy_coef), actor_optimizer_steps=self.actor_optimizer_steps, critic_optimizer_steps=self.critic_optimizer_steps)
        if self.primaldual is not None:
            result.update(constraint_cost_mean=float(self.last_mean_costs.mean()), primaldual_lambda_mean=float(self.multipliers.mean()), primaldual_updates=self.dual_updates)
        return result

def _metadata(observation, env, config, seed):
    algorithm = _canonical_algorithm(config.get('algorithm', 'shared_dqn'))
    if config.get('power_policy','discrete') not in ('discrete','categorical'):raise ValueError('Only categorical power policies are supported')
    if config.get('primaldual_learning',False):raise ValueError('Adaptive dual learning is not part of the declared study')
    for flag in ('ppo_value_normalization', 'ppo_recurrent_batching', 'teacher_pretrain', 'save_initial_checkpoint'):
        if not isinstance(config.get(flag, False), bool):
            raise ValueError(flag + ' must be boolean')
    power_policy = config.get('power_policy', 'categorical')
    if power_policy == 'discrete':
        power_policy = 'categorical'
    if power_policy not in {'categorical', 'continuous_beta', 'hybrid_beta'}:
        raise ValueError('power_policy must be categorical, continuous_beta or hybrid_beta')
    if power_policy in ('continuous_beta', 'hybrid_beta'):
        if algorithm != 'mappo':
            raise UnsupportedAlgorithmError('continuous_beta power policy is supported only by MAPPO')
        if 'power_bounds' not in observation:
            raise ValueError('continuous_beta requires causal observation power_bounds')
    primaldual = _primaldual_options(config)
    if primaldual is not None and algorithm not in {'mappo'}:
        raise UnsupportedAlgorithmError('primaldual_learning is supported only by PPO')
    n_agents, local_dim = observation['local'].shape
    n_actions = observation['action_mask'].shape[-1]
    central = False
    joint_count = n_actions ** n_agents
    if False and joint_count > int(config.get('max_joint_actions', 4096)):
        raise UnsupportedAlgorithmError(f"{algorithm} requires {n_actions}**{n_agents}={joint_count} joint actions; max_joint_actions={config.get('max_joint_actions', 4096)}. Use shared Q learning or MAPPO.")
    if config.get('actor_recurrent', False) and algorithm not in {'mappo'}:
        raise UnsupportedAlgorithmError('actor_recurrent is supported by MAPPO; Q learning uses explicit observation_history')
    use_id = bool(config.get('use_agent_id', config.get('actor_agent_id', False)))
    actor_dim = local_dim + (n_agents if use_id else 0)
    serial_config = _jsonable(config)
    signature = {key: value for key, value in serial_config.items() if any((part in key.lower() for part in ('state', 'observ', 'history', 'csi', 'top_k', 'joint', 'power', 'agent_id')))}
    refinement = _ppo_refinement_options(config) if algorithm in {'mappo'} else None
    metadata = dict(format_version='research_v2_learning_v1', algorithm=algorithm, config=serial_config, config_sha256=hashlib.sha256(json.dumps(serial_config, sort_keys=True, separators=(',', ':')).encode()).hexdigest(), seed=int(seed), n_agents=n_agents, n_actions=n_actions, local_dim=local_dim, global_dim=observation['global'].size, actor_input_dim=actor_dim, input_dim=actor_dim, output_dim=n_actions, joint_action_count=None, hidden_sizes=list(config.get('hidden_sizes', [128, 128])), use_agent_id=use_id, actor_uses_global=False, parameter_sharing=not False and (not False), centralized_critic=algorithm == 'mappo', actor_recurrent=bool(config.get('actor_recurrent', False)), ppo_optimization=_ppo_optimization_options(config) if algorithm in {'mappo'} else None, ppo_refinement=refinement, learning_revision='power_control_training_v1' if refinement is not None and _uses_ppo_refinement(refinement) else 'power_control_training_v1', recurrent_size=int(config.get('recurrent_size', config.get('gru_hidden_size', 64))), observation_signature=signature, action_semantics=_jsonable(getattr(env, 'action_semantics', 'joint_UE_and_power_index' if config.get('joint_scheduling', False) else 'power_level_index')), constraint_learning='fixed reward constants; no multiplier/dual adaptation', fixed_n_agents=bool(use_id or False), generalization_scope='parameter sharing alone does not establish topology generalization')
    if power_policy == 'continuous_beta':
        metadata.update(power_policy=power_policy, actor_output_dim=2, output_dim=2, actor_distribution='independent affine Beta(softplus(alpha_head)+1, softplus(beta_head)+1)', policy_action_mode='physical_power_w', power_bounds_source='causal observation power_bounds', deterministic_action='Beta mean mapped into each current physical power interval', likelihood_measure='physical watts; log_prob = Beta.log_prob(u) - log(interval width)', entropy_measure='differential entropy in watts; unit_entropy also logged', learning_revision='power_control_training_v1')
    if power_policy == 'hybrid_beta':
        metadata.update(power_policy='hybrid_beta', actor_output_dim=3, output_dim=3, actor_distribution='Bernoulli OFF/ON + conditional affine Beta ON', policy_action_mode='physical_power_w', deterministic_action='ON if probability>=0.5, then conditional Beta mean; otherwise exact OFF', likelihood_measure='OFF atom and continuous ON watts', entropy_measure='unit-power mixed entropy regularizer; physical watt entropy diagnostic only', learning_revision='power_control_training_v1')
    if config.get('ppo_value_normalization', False):
        metadata.update(value_normalization='PopArt TRAIN-only moments; output-preserving head rescale', learning_revision='power_control_training_v1')
    if primaldual is not None:
        metadata.update(constraint_learning='TRAIN-only rollout primal-dual adaptation; frozen for validation and TEST', training_objective='environment normalized team reward minus lambda dot unscaled constraint_costs', evaluation_objective='base environment objective and separate constraint metrics; no multiplier adaptation', constraint_order=[f'sector_{index + 1}' for index in range(7)] + ['absolute_ue_upper_tail'], learning_revision='power_control_training_v1')
    return metadata

def _save(path, metadata, system):
    path = Path(path)
    payload = dict(metadata)
    if isinstance(system, _QSystem):
        payload.update(network_state_dict=system.online.state_dict(), target_state_dict=system.target.state_dict())
    else:
        payload.update(actor_state_dict=system.actor.state_dict(), critic_state_dict=system.critic.state_dict())
    if isinstance(system, _PPOSystem):
        payload['ppo_training_state'] = system.training_state()
        if system.primaldual is not None:
            payload['primaldual_state'] = system.primaldual_state()
        if system.separate_optimizers:
            payload['optimizer_mode'] = 'separate_actor_critic'
            payload['actor_optimizer_state_dict'] = system.actor_optimizer.state_dict()
            payload['critic_optimizer_state_dict'] = system.critic_optimizer.state_dict()
        else:
            payload['optimizer_mode'] = 'shared'
            payload['optimizer_state_dict'] = system.optimizer.state_dict()
    else:
        payload['optimizer_state_dict'] = system.optimizer.state_dict()
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)

def load_policy(path, device='cpu'):
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    metadata = {key: value for key, value in payload.items() if not key.endswith('state_dict')}
    metadata['algorithm']=_canonical_algorithm(metadata['algorithm'])
    if metadata.get('power_policy','categorical') not in ('categorical','discrete'):raise ValueError('Only categorical power policies are supported')
    if metadata.get('format_version') != 'research_v2_learning_v1':
        raise ValueError('Unsupported checkpoint serialization format')
    if metadata['algorithm'] in {'mappo'}:
        actor = SharedActor(metadata['actor_input_dim'], metadata.get('actor_output_dim', metadata['n_actions']), metadata['hidden_sizes'], metadata['actor_recurrent'], metadata['recurrent_size']).to(device)
        critic = CentralCritic(metadata['global_dim'], metadata['n_agents'], metadata['hidden_sizes']).to(device)
        if metadata.get('config', {}).get('ppo_value_normalization', False):
            critic = PopArtCritic(critic).to(device)
        actor.load_state_dict(payload['actor_state_dict'])
        critic.load_state_dict(payload['critic_state_dict'])
        actor.eval()
        critic.eval()
        return Policy(metadata, actor=actor, critic=critic, device=device)
    network_class = QNetwork
    network = network_class(metadata['input_dim'], metadata['output_dim'], metadata['hidden_sizes']).to(device)
    network.load_state_dict(payload['network_state_dict'])
    network.eval()
    return Policy(metadata, network=network, device=device)

def _evaluate(factory, policy, config, seed):
    metric_name = config.get('validation_metric', 'central_reward')
    values, rewards, interactions = ([], [], 0)
    for episode in range(int(config.get('validation_episodes', 1))):
        env = factory()
        observation = _reset(env, int(config.get('validation_environment_seed', seed + 100000)) + episode)
        policy.reset()
        episode_values, episode_rewards = ([], [])
        while True:
            action = policy(observation)
            next_observation, reward, terminated, truncated, info = env.step_powers(action) if policy.is_continuous else env.step(action)
            central = _central_reward(reward, info)
            metric = central if metric_name in {'central_reward', 'reward'} else info.get(metric_name)
            if metric is None or not np.isscalar(metric) or (not np.isfinite(float(metric))):
                _close(env)
                raise ValueError(f'Validation metric {metric_name!r} must be a finite scalar in step info')
            episode_values.append(float(metric))
            episode_rewards.append(central)
            interactions += 1
            if terminated or truncated:
                break
            observation = _observation(next_observation)
        values.append(float(np.mean(episode_values)))
        rewards.append(float(np.mean(episode_rewards)))
        _close(env)
    return dict(validation_metric=float(np.mean(values)), validation_reward=float(np.mean(rewards)), validation_interactions=interactions, validation_metric_name=metric_name)

def train(env_factory, validation_factory, cfg, out, seed=42):
    """Train only through env_factory; checkpoint selection opens fixed VAL only."""
    config = dict(cfg)
    _seed(seed, config)
    device = _device(config)
    steps = int(config.get('training_steps', 200000))
    if steps < 1:
        raise ValueError('training_steps must be a positive physical interaction budget')
    env = env_factory()
    observation = _reset(env, int(config.get('environment_seed', seed)))
    try:
        metadata = _metadata(observation, env, config, seed)
    except Exception:
        _close(env)
        raise
    output = Path(out)
    output.mkdir(parents=True, exist_ok=True)
    is_ppo = metadata['algorithm'] in {'mappo'}
    system = _PPOSystem(metadata, config, seed, device) if is_ppo else _QSystem(metadata, config, seed, device)
    count_parameters = lambda network: sum((parameter.numel() for parameter in network.parameters()))
    decision_parameters = count_parameters(system.actor if is_ppo else system.online)
    critic_parameters = count_parameters(system.critic) if is_ppo else 0
    metadata['network_parameters'] = dict(decision_network=decision_parameters, critic=critic_parameters, trainable_total=decision_parameters + critic_parameters, target_network=0 if is_ppo else count_parameters(system.target))
    metadata['parameter_count'] = metadata['network_parameters']['trainable_total']
    initialized_path, pretrained_path = (None, None)
    if config.get('teacher_pretrain', False):
        if not is_ppo:
            raise UnsupportedAlgorithmError('Teacher pretraining requires PPO')
        from .distillation import pretrain_actor
        metadata['teacher_pretraining'] = pretrain_actor(system, config, seed)
        metadata.update(training_steps=0, updates=0)
        pretrained_path = output / 'pretrained.pt'
        _save(pretrained_path, metadata, system)
        system.reset()
    elif config.get('save_initial_checkpoint', False):
        initialized_path = output / 'initialized.pt'
        _save(initialized_path, dict(metadata, training_steps=0, updates=0), system)
    best_path, last_path = (output / 'best.pt', output / 'last.pt')
    validation_interval = max(1, int(config.get('validation_interval', 10000)))
    next_validation = validation_interval
    best_score = -float('inf')
    step, episode, episode_length, validation_interactions = (0, 0, 0, 0)
    episode_return, episode_start = (0.0, True)
    snapshots = []
    start_time = time.perf_counter()
    fields = ['step', 'episode', 'central_reward', 'mean_agent_reward', 'episode_return', 'episode_length', 'epsilon', 'loss', 'q_mean', 'target_mean', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'gradient_norm', 'value_loss_unclipped', 'value_clip_fraction', 'value_error_abs_mean', 'actor_gradient_norm', 'critic_gradient_norm', 'actor_learning_rate', 'critic_learning_rate', 'entropy_coef', 'kl_early_stop', 'kl_early_stop_count', 'actor_step_applied', 'critic_step_applied', 'actor_optimizer_steps', 'critic_optimizer_steps', 'metrics_json']
    if is_ppo and system.is_continuous:
        fields.append('unit_entropy')
    if is_ppo and system.is_hybrid:
        fields.append('physical_entropy')
    if is_ppo and isinstance(system.critic, PopArtCritic):
        fields.extend(['value_error_raw_abs_mean', 'value_normalization_std'])
    if is_ppo and system.primaldual is not None:
        fields.extend(['learning_reward', 'constraint_penalty', 'constraint_costs_json', 'primaldual_multipliers_json', 'constraint_cost_mean', 'primaldual_lambda_mean', 'primaldual_updates'])
    with (output / 'convergence.csv').open('w', newline='', encoding='utf-8') as stream, (output / 'validation.csv').open('w', newline='', encoding='utf-8') as validation_stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        validation_writer = csv.DictWriter(validation_stream, fieldnames=['step', 'validation_metric', 'validation_reward', 'validation_interactions', 'validation_metric_name'])
        writer.writeheader()
        validation_writer.writeheader()
        while step < steps:
            rollout, rows = ([], [])
            horizon = min(max(1, int(config.get('rollout_steps', 2048))), steps - step, next_validation - step) if is_ppo else 1
            for _ in range(horizon):
                epsilon = None if is_ppo else system.epsilon(step)
                if is_ppo:
                    actions, logp, values, hidden = system.act(observation)
                else:
                    actions = system.act(observation, epsilon)
                next_raw, rewards, terminated, truncated, info = env.step_powers(actions) if is_ppo and system.is_continuous else env.step(actions)
                actual_next = info.get('final_observation', next_raw)
                next_observation = _observation(actual_next, terminal=bool(terminated))
                if is_ppo:
                    next_values = np.zeros(metadata['n_agents'], np.float32) if terminated else system.value(next_observation)
                    rollout.append(dict(local=system._local(observation), **{'global': observation['global']}, masks=observation['action_mask'], actions=np.asarray(actions, np.float64 if system.is_continuous else np.int64), old_logp=logp, values=values, next_values=next_values, rewards=_learning_rewards(rewards, info, config, metadata['n_agents']), terminated=bool(terminated), truncated=bool(truncated), hidden=hidden, episode_start=bool(episode_start)))
                    if system.is_continuous:
                        rollout[-1].update(bounds=observation['power_bounds'].copy(), unit_actions=system.last_unit_action.copy())
                    if system.is_hybrid:
                        rollout[-1]['gate_actions'] = system.last_gate_action.copy()
                    if system.primaldual is not None:
                        rollout[-1]['constraint_costs'] = _constraint_costs(info)
                else:
                    system.store(observation, actions, rewards, next_observation, terminated, truncated, info)
                step += 1
                episode_length += 1
                central = _central_reward(rewards, info)
                episode_return += central
                row = dict(step=step, episode=episode, central_reward=central, mean_agent_reward=float(np.mean(rewards)), epsilon=epsilon, metrics_json=json.dumps(_jsonable({key: value for key, value in info.items() if np.isscalar(value) and (not isinstance(value, (str, bytes)))}), separators=(',', ':')))
                if is_ppo and system.primaldual is not None:
                    costs = rollout[-1]['constraint_costs']
                    penalty = float(system.multipliers @ costs)
                    row.update(learning_reward=float(np.mean(rollout[-1]['rewards'])) - penalty, constraint_penalty=penalty, constraint_costs_json=json.dumps(costs.tolist()), primaldual_multipliers_json=json.dumps(system.multipliers.tolist()))
                if not is_ppo:
                    if step >= int(config.get('learning_starts', 5000)) and len(system.replay) >= int(config.get('batch_size', 128)) and (step % max(1, int(config.get('train_frequency', 1))) == 0):
                        row.update(system.update())
                    if step % max(1, int(config.get('target_update_interval', 1000))) == 0:
                        system.target.load_state_dict(system.online.state_dict())
                if terminated or truncated:
                    row.update(episode_return=episode_return, episode_length=episode_length)
                    episode += 1
                    episode_return, episode_length, episode_start = (0.0, 0, True)
                    _close(env)
                    if is_ppo:
                        system.reset()
                    if step < steps:
                        env = env_factory()
                        observation = _reset(env, int(config.get('environment_seed', seed)) + episode)
                else:
                    observation, episode_start = (next_observation, False)
                rows.append(row)
            if is_ppo:
                system.set_training_progress(step, steps)
                rows[-1].update(system.update(rollout))
            writer.writerows(rows)
            if step >= next_validation or step == steps:
                policy = Policy(metadata, actor=system.actor, critic=system.critic, device=device) if is_ppo else Policy(metadata, network=system.online, device=device)
                validation = _evaluate(validation_factory, policy, config, seed)
                validation_interactions += validation['validation_interactions']
                validation_writer.writerow(dict(step=step, **validation))
                metadata.update(training_steps=step, updates=system.updates, optimizer_steps=system.optimizer_steps, training_agent_transitions=step * metadata['n_agents'], episodes_completed=episode, validation_interactions_total=validation_interactions, **validation)
                if is_ppo:
                    metadata['ppo_training_state'] = system.training_state()
                path = output / f'step_{step:09d}.pt'
                _save(path, metadata, system)
                snapshots.append(str(path))
                score = validation['validation_metric']
                if config.get('validation_metric_mode', 'max') == 'min':
                    score = -score
                if score > best_score:
                    best_score = score
                    _save(best_path, metadata, system)
                while next_validation <= step:
                    next_validation += validation_interval
                stream.flush()
                validation_stream.flush()
                print(f"{metadata['algorithm']} seed {seed}: {step}/{steps} physical steps; VAL {validation['validation_metric_name']}={validation['validation_metric']:.5g}", flush=True)
        _save(last_path, metadata, system)
    _close(env)
    result = dict(algorithm=metadata['algorithm'], seed=int(seed), status='completed_budget', steps=steps, training_steps=steps, training_agent_transitions=steps * metadata['n_agents'], updates=system.updates, optimizer_steps=system.optimizer_steps, checkpoint=str(best_path), best_checkpoint=str(best_path), last_checkpoint=str(last_path), validation_checkpoint_paths=snapshots, validation_interactions=validation_interactions, pretrained_checkpoint=str(pretrained_path) if pretrained_path is not None else None, initialized_checkpoint=str(initialized_path) if initialized_path is not None else None, best_validation_score=best_score, validation_metric_name=config.get('validation_metric', 'central_reward'), seconds=time.perf_counter() - start_time, device=str(device), metadata=metadata, replay_transitions=system.transitions if not is_ppo else None)
    (output / 'summary.json').write_text(json.dumps(_jsonable(result), indent=2), encoding='utf-8')
    return result
