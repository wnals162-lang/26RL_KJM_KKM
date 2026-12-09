"""Plotting helpers for saved public experiment evidence."""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
METRICS = ('pf_utility', 'network_mbps', 'mean_ue_mbps', 'p05_ue_mbps', 'jain_fairness', 'main_mbps', 'mean_linear_sinr', 'mean_db_sinr', 'total_power_w', 'energy_efficiency_mbit_j', 'inference_ms', 'environment_ms', 'objective_mean_raw', 'normalized_reward_mean')
ALL_METRICS = METRICS + tuple(('full_' + key for key in METRICS))

def _number(value):
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None

def _stat(rows, key):
    values = [number for row in rows if (number := _number(row.get(key))) is not None]
    return dict(mean=float(np.mean(values)) if values else None, std=float(np.std(values, ddof=1)) if len(values) > 1 else None, n=len(values))

def _statistics(rows):
    result = {}
    for key in ALL_METRICS:
        stats = _stat(rows, key)
        if stats['n']:
            result.update({key + '_' + stat: value for stat, value in stats.items()})
    return result

def _csv(path, rows, preferred=()):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    keys = list(dict.fromkeys([*preferred, *sorted({key for row in rows for key in row})]))
    if not keys:
        keys = ['status']
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})
    return path

def _slug(value):
    return re.sub('[^A-Za-z0-9_.-]+', '_', str(value)).strip('._')[:85] or 'unnamed'

def _plotter(cache_directory):
    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache_directory))
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.2, 'figure.dpi': 120, 'savefig.dpi': 160, 'axes.spines.top': False, 'axes.spines.right': False})
    return plt

def _save(fig, path, plt):
    fig.tight_layout()
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return Path(path)

def _fmt(value, digits=3):
    number = _number(value)
    return '—' if number is None else f'{number:,.{digits}f}'

def _mean_std(row, key):
    mean = _fmt(row.get(key + '_mean'))
    std = _number(row.get(key + '_std'))
    return mean + (f' ± {std:.3f}' if std is not None else '')

def _safe_text(value):
    return str(value).replace('|', '/').replace('\n', ' ')

def _relative(path, root):
    return Path(path).relative_to(root).as_posix()

def _group_token(group):
    encoded = json.dumps(group, separators=(',', ':')).encode()
    return _slug('__'.join(group))[:32] + '_' + hashlib.sha256(encoded).hexdigest()[:8]

def _method_key(row):
    return (str(row.get('case_id', row.get('label', row.get('algorithm', 'unknown')))), str(row.get('label', row.get('algorithm', 'unknown'))), str(row.get('algorithm', 'unknown')), bool(row.get('oracle', False)))

def _matched_figure(group, rows, figures, plt):
    metrics = [(key, label) for key, label in (('pf_utility', 'PF utility'), ('network_mbps', 'Throughput (Mbit/s)'), ('p05_ue_mbps', '5th-percentile UE (Mbit/s)'), ('total_power_w', 'Total power (W)')) if any((row.get(key + '_n', 0) for row in rows))]
    if not metrics:
        return None
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.5 * len(metrics), max(3.5, 0.47 * len(rows) + 1.8)), squeeze=False)
    labels = [str(row['label']) + (' [oracle]' if row['oracle'] else '') + f" (n={row['seed_count']})" for row in rows]
    for ax, (key, label) in zip(axes[0], metrics):
        indices = [i for i, row in enumerate(rows) if _number(row.get(key + '_mean')) is not None]
        bars = ax.barh(indices, [rows[i][key + '_mean'] for i in indices], xerr=[rows[i].get(key + '_std') or 0.0 for i in indices], capsize=3, color=['#8b5a9b' if rows[i]['oracle'] else '#087f8c' for i in indices])
        for bar, i in zip(bars, indices):
            if rows[i]['oracle']:
                bar.set_hatch('//')
        ax.set_yticks(np.arange(len(rows)), labels)
        ax.invert_yaxis()
        ax.set_xlabel(label)
    fig.suptitle('Matched TEST: ' + ' | '.join(group) + '\nSample SD across seeds; a single baseline has no seed error bar', fontsize=10)
    return _save(fig, figures / ('test_metrics_' + _group_token(group) + '.png'), plt)

def _cdf_figure(root, group, rows, figures, plt, warnings):
    methods = defaultdict(list)
    raw_root = (root / 'raw/test').resolve()
    for row in rows:
        case = str(row.get('case_id', ''))
        seed = row.get('seed')
        if not case or seed is None:
            continue
        path = (raw_root / f'{case}_seed{seed}.npz').resolve()
        if not path.is_relative_to(raw_root):
            warnings.append('Skipped raw path outside raw/test: ' + case)
            continue
        if not path.exists():
            warnings.append('CDF trajectory missing: ' + path.name)
            continue
        try:
            with np.load(path, allow_pickle=False) as stored:
                if 'ue_mean_mbps' not in stored:
                    continue
                values = np.asarray(stored['ue_mean_mbps'], dtype=float)
            if values.ndim != 2 or not values.size or (not np.isfinite(values).all()) or np.any(values < 0):
                raise ValueError('ue_mean_mbps requires a finite nonnegative episode-by-UE matrix')
            methods[_method_key(row)].append(values.ravel())
        except (OSError, ValueError, EOFError) as error:
            warnings.append(f'Skipped CDF input {path.name}: {error}')
    if not methods:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    for (_, label, _, oracle), arrays in sorted(methods.items()):
        values = np.sort(np.concatenate(arrays))
        ax.step(values, np.arange(1, len(values) + 1) / len(values), where='post', label=label + (' [oracle]' if oracle else '') + f' ({len(arrays)} seed files)')
    ax.set(xlabel='Per-UE episode-mean throughput (Mbit/s)', ylabel='Empirical cumulative probability', ylim=(0, 1.01))
    ax.set_title('TEST throughput CDF: ' + ' | '.join(group) + '\nPooled episode/UE values; correlated samples, not independent seed confidence intervals', fontsize=9)
    ax.legend(fontsize=8, loc='best')
    return _save(fig, figures / ('test_throughput_cdf_' + _group_token(group) + '.png'), plt)

def _convergence_figures(root, figures, plt, warnings):
    cases = defaultdict(list)
    for path in sorted((root / 'cases').glob('*/seed*/convergence.csv')):
        try:
            with path.open(newline='', encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            cases[path.parents[1].name].append((path.parent.name, rows))
        except (OSError, csv.Error) as error:
            warnings.append(f'Skipped convergence log {path}: {error}')
    result = []
    for case, runs in sorted(cases.items()):
        losses = [key for key in ('loss', 'policy_loss', 'value_loss') if any((_number(row.get(key)) is not None for _, rows in runs for row in rows))]
        if not any((_number(row.get('central_reward')) is not None for _, rows in runs for row in rows)):
            continue
        fig, axes = plt.subplots(2 if losses else 1, 1, figsize=(9, 7 if losses else 4), squeeze=False)
        reward_ax = axes[0, 0]
        for seed, rows in runs:
            values = [(_number(row.get('step')) or float(index + 1), _number(row.get('central_reward'))) for index, row in enumerate(rows) if _number(row.get('central_reward')) is not None]
            if not values:
                continue
            steps, rewards = map(np.asarray, zip(*values))
            window = min(100, max(1, len(rewards) // 100))
            smooth = np.convolve(rewards, np.ones(window) / window, mode='valid')
            smooth_steps = steps[window - 1:]
            stride = max(1, len(smooth) // 5000)
            reward_ax.plot(smooth_steps[::stride], smooth[::stride], label=f'{seed}; trailing mean {window} samples', linewidth=1)
            if losses:
                for key in losses:
                    pairs = [(_number(row.get('step')) or float(index + 1), _number(row.get(key))) for index, row in enumerate(rows) if _number(row.get(key)) is not None]
                    if pairs:
                        x, y = zip(*pairs)
                        axes[1, 0].plot(x, y, label=f'{seed}: {key}', linewidth=0.9)
        reward_ax.set(xlabel='Physical environment interactions', ylabel='Normalized central reward', title=f'{case}: observed training trajectory (not convergence proof)')
        reward_ax.legend(fontsize=8)
        if losses:
            axes[1, 0].set(xlabel='Physical environment interactions', ylabel='Recorded optimization loss')
            axes[1, 0].legend(fontsize=8)
        result.append(_save(fig, figures / ('convergence_' + _slug(case) + '.png'), plt))
    return result
