"""Notebook views and a subprocess bridge to the unchanged experiment CLI.

This module does not implement learning, change seeds, select models, or fit
statistics. Importing it never starts an experiment.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime
import html
import io
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

METHODS = {
    'pf_full_grid025': 'Full power', 'pf_random_grid025': 'Random power',
    'dqn': 'DQN', 'ddqn': 'DDQN', 'mappo_gru': 'MAPPO-GRU, no BC',
    'mappo_gru_bc': 'MAPPO-GRU + BC',
}
METRICS = [('network_mbps', 'Network throughput', 'Mbps'),
           ('p05_ue_mbps', '5th-percentile UE throughput', 'Mbps'),
           ('energy_efficiency_mbit_j', 'Transmit energy efficiency', 'Mbit/J')]


def find_root(start=None):
    path = Path(start or Path.cwd()).resolve()
    for candidate in (path, *path.parents):
        if (candidate/'run_experiment.py').is_file() and (candidate/'umi').is_dir():
            return candidate
    raise FileNotFoundError('Open the notebook inside rl-power-control, or pass its folder to find_root().')


def experiment_python(root):
    root = Path(root).resolve()
    candidates = [root/'.venv/Scripts/python.exe', root/'.venv/bin/python']
    return next((str(path) for path in candidates if path.is_file()), sys.executable)


def cli_command(root, phase, profile='pilot', out=None, workers=2, python=None):
    root = Path(root).resolve()
    if phase not in {'check', 'plan', 'prepare', 'train', 'test', 'report', 'all'}:
        raise ValueError('Use one of the documented CLI phases.')
    if profile not in {'smoke', 'pilot', 'full'} or workers not in (1, 2, 3):
        raise ValueError('Invalid profile or worker count.')
    command = [str(python or experiment_python(root)), '-u', str(root/'run_experiment.py'),
               phase, '--profile', profile, '--workers', str(workers)]
    if out is not None:
        path = Path(out)
        command += ['--out', str((root/path).resolve() if not path.is_absolute() else path.resolve())]
    return command


def _json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def read_csv(path):
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))
    except FileNotFoundError:
        return []


def _csv_tail(path, count):
    """Read complete trailing log rows without rescanning an 80k-step file.

    The experiment writer puts JSON diagnostics in a single CSV line with
    embedded newlines escaped by json.dumps. An in-progress final line is skipped.
    """
    try:
        with Path(path).open('rb') as stream:
            header = stream.readline()
            first = stream.tell()
            stream.seek(0, 2)
            end = stream.tell()
            size = max(8192, count*512)
            while True:
                start = max(first, end-size)
                stream.seek(start)
                data = stream.read()
                if start>first:
                    data = data.partition(b'\n')[2]
                lines = data.splitlines(keepends=True)
                if lines and not lines[-1].endswith(b'\n'):
                    lines.pop()
                if len(lines)>=count or start==first:
                    text = (header+b''.join(lines[-count:])).decode('utf-8-sig', errors='replace')
                    return list(csv.DictReader(io.StringIO(text)))
                size *= 2
    except FileNotFoundError:
        return []


def _number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def table(rows, columns=None):
    """Display without requiring pandas; return the same rows for inspection."""
    from IPython.display import HTML, display
    if not rows:
        print('No saved rows yet.')
        return rows
    columns = columns or list(rows[0])
    head = ''.join('<th>'+html.escape(str(key))+'</th>' for key in columns)
    body = ''.join('<tr>'+''.join('<td>'+html.escape(str(row.get(key, '')))+'</td>'
        for key in columns)+'</tr>' for row in rows)
    display(HTML('<div style="overflow:auto"><table><thead><tr>'+head+
        '</tr></thead><tbody>'+body+'</tbody></table></div>'))
    return rows


def training_snapshot(out):
    """Observed CSV steps count training only, not channel generation/VAL/TEST."""
    out = Path(out)
    rows = []
    for job in _json(out/'training_plan.json', []) or []:
        folder = out/'cases'/job['case_id']/f"seed{job['seed']}"
        log = _csv_tail(folder/'convergence.csv', 1)
        steps = [_number(row.get('step')) for row in log]
        observed = max((int(step) for step in steps if step is not None), default=0)
        budget = int(job['config']['training_steps'])
        summary = _json(folder/'summary.json', {}) or {}
        rows.append(dict(method=job['label'], seed=job['seed'],
            observed_training_steps=observed, training_budget=budget,
            training_percent=round(100*min(observed, budget)/budget, 1),
            training_complete=summary.get('status')=='completed_budget'))
    return rows


def validation_points(out):
    out = Path(out)
    if (out/'validation_learning.csv').is_file():
        return read_csv(out/'validation_learning.csv')
    points = []
    for job in _json(out/'training_plan.json', []) or []:
        path = out/'cases'/job['case_id']/f"seed{job['seed']}"/'validation_candidates.json'
        for candidate in _json(path, []) or []:
            points.append(dict(label=job['label'], seed=job['seed'],
                training_steps=candidate['training_steps'],
                pf_utility=candidate['metrics']['pf_utility']))
    return points


def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def figure_png(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format='png', dpi=130, bbox_inches='tight')
    return buffer.getvalue()


def show_figure(figure):
    from IPython.display import Image, display
    if figure is not None:
        display(Image(data=figure_png(figure)))
        _plt().close(figure)


def plot_training(out, last_rows=None):
    """Plot actual reward/loss logs; never substitute VAL utility for reward."""
    out = Path(out)
    jobs = _json(out/'training_plan.json', []) or []
    labels = [name for name in METHODS if any(job['label']==name for job in jobs)]
    if not labels:
        return None
    plt = _plt()
    import numpy as np
    figure, axes = plt.subplots(len(labels), 2, figsize=(12, 2.8*len(labels)), squeeze=False)
    for index, label in enumerate(labels):
        reward_ax, loss_ax = axes[index]
        for job in (job for job in jobs if job['label']==label):
            path = out/'cases'/job['case_id']/f"seed{job['seed']}"/'convergence.csv'
            rows = _csv_tail(path, last_rows) if last_rows else read_csv(path)
            pairs = [(_number(row.get('step')), _number(row.get('central_reward'))) for row in rows]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            if pairs:
                x, y = map(np.asarray, zip(*pairs))
                window = min(100, max(1, len(y)//50))
                smooth = np.convolve(y, np.ones(window)/window, mode='valid')
                stride = max(1, len(smooth)//2000)
                reward_ax.plot(x[window-1:][::stride], smooth[::stride],
                    label=f"seed {job['seed']}, trailing mean {window}")
            for key in ('loss', 'policy_loss', 'value_loss'):
                values = [(_number(row.get('step')), _number(row.get(key))) for row in rows]
                values = [(x, y) for x, y in values if x is not None and y is not None]
                if values:
                    x, y = zip(*values)
                    loss_ax.plot(x, y, label=f"seed {job['seed']}: {key}", alpha=.8)
        reward_ax.set(title=METHODS[label]+' — TRAIN reward', ylabel='Normalized team reward')
        loss_ax.set(title=METHODS[label]+' — optimizer losses', ylabel='Logged loss')
        for axis in (reward_ax, loss_ax):
            axis.set_xlabel('Physical training slots')
            axis.grid(alpha=.2)
            if axis.lines:
                axis.legend(fontsize=7)
            else:
                axis.text(.5, .5, 'No saved values yet', transform=axis.transAxes, ha='center')
    suffix = f'; latest {last_rows} saved rows/run' if last_rows else ''
    figure.suptitle('Observed training logs; loss scales differ across methods'+suffix, fontsize=12)
    figure.tight_layout()
    return figure


def plot_validation(out):
    points = validation_points(out)
    if not points:
        return None
    plt = _plt()
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, label in zip(axes.flat, ('dqn', 'ddqn', 'mappo_gru', 'mappo_gru_bc')):
        seeds = sorted({int(row['seed']) for row in points if row['label']==label})
        for seed in seeds:
            rows = sorted((row for row in points if row['label']==label and int(row['seed'])==seed),
                key=lambda row: float(row['training_steps']))
            axis.plot([float(row['training_steps']) for row in rows],
                [float(row['pf_utility']) for row in rows], 'o-', label=f'seed {seed}')
        axis.set(title=METHODS[label], xlabel='Physical RL training slots', ylabel='Full-bank VAL PF utility')
        axis.grid(alpha=.2)
        if seeds:
            axis.legend(fontsize=8)
    figure.suptitle('VAL checkpoint evaluations; step 0 is after BC only in the BC group', fontsize=12)
    figure.tight_layout()
    return figure


def test_rows(out):
    out = Path(out)
    if (out/'test_by_seed.csv').is_file():
        return read_csv(out/'test_by_seed.csv')
    return _json(out/'test_results.json', []) or []


def plot_test(out):
    rows = test_rows(out)
    if not rows:
        return None
    plt = _plt()
    import numpy as np
    figure, axes = plt.subplots(1, 3, figsize=(14, 5))
    labels = [label for label in METHODS if any(row['label']==label for row in rows)]
    for axis, (metric, title, unit) in zip(axes, METRICS):
        for index, label in enumerate(labels):
            values = [_number(row.get(metric)) for row in rows if row['label']==label]
            values = np.asarray([value for value in values if value is not None])
            if not len(values):
                continue
            sd = float(values.std(ddof=1)) if len(values)>1 else None
            axis.bar(index, values.mean(), yerr=sd, capsize=4, color=plt.cm.tab10(index))
            axis.scatter([index]*len(values), values, s=15, color='black', zorder=3)
        axis.set(title=title, ylabel=unit, xticks=range(len(labels)),
            xticklabels=[METHODS[label] for label in labels])
        axis.tick_params(axis='x', labelrotation=60, labelsize=8)
        axis.grid(axis='y', alpha=.2)
    complete = (Path(out)/'test_by_seed.csv').is_file() or bool((_json(Path(out)/'completion.json', {}) or {}).get('test_complete'))
    figure.suptitle(('Completed TEST' if complete else 'Partial TEST — not final')+
        ': seed means ± sample SD; dots are saved seed results, not CI', fontsize=12)
    figure.tight_layout()
    return figure


def show_saved_images(out, names):
    from IPython.display import Image, display
    for name in names:
        path = Path(out)/'figures'/name
        if path.is_file():
            print(name)
            display(Image(filename=str(path), width=1100))


def _stop_process_tree(process):
    if process.poll() is not None:
        return
    if os.name=='nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW, check=False)
    else:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_cli(root, phase, profile='pilot', out=None, workers=2, python=None,
            live_plot=True, refresh_seconds=60):
    """Run exactly the CLI in a child interpreter (safe for Windows spawn)."""
    root = Path(root).resolve()
    command = cli_command(root, phase, profile, out, workers, python)
    out = Path(out or root/'results'/profile)
    if not out.is_absolute():
        out = (root/out).resolve()
    logs = root/'logs/notebook'
    logs.mkdir(parents=True, exist_ok=True)
    log = logs/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+phase+'.log')
    print('CLI:', subprocess.list2cmdline(command), flush=True)
    print('Log:', log, flush=True)
    environment = os.environ.copy()
    environment.update(PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
    options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {'start_new_session': True}
    process = subprocess.Popen(command, cwd=root, env=environment, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1, **options)
    lines = queue.Queue()
    def pump():
        try:
            for line in process.stdout:
                lines.put(line)
        finally:
            process.stdout.close()
            lines.put(None)
    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    display_handle = None
    last_plot = time.monotonic()
    ended = False
    try:
        with log.open('w', encoding='utf-8') as stream:
            while not ended:
                try:
                    line = lines.get(timeout=.2)
                    if line is None:
                        ended = True
                    else:
                        print(line, end='', flush=True)
                        stream.write(line)
                        stream.flush()
                except queue.Empty:
                    pass
                if live_plot and time.monotonic()-last_plot>=refresh_seconds:
                    snapshot = training_snapshot(out)
                    if snapshot:
                        done = sum(row['observed_training_steps'] for row in snapshot)
                        total = sum(row['training_budget'] for row in snapshot)
                        print(f'Observed TRAIN steps {done}/{total}; channel/VAL/TEST work excluded.', flush=True)
                    figure = plot_training(out, last_rows=5000)
                    if figure is not None:
                        try:
                            from IPython.display import Image, display
                            item = Image(data=figure_png(figure))
                            if display_handle is None:
                                display_handle = display(item, display_id=True)
                            else:
                                display_handle.update(item)
                        finally:
                            _plt().close(figure)
                    last_plot = time.monotonic()
            code = process.wait()
            reader.join(timeout=2)
        if code:
            raise subprocess.CalledProcessError(code, command)
        return log
    except BaseException:
        _stop_process_tree(process)
        raise
