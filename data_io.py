from pathlib import Path
import json
from simulation_core.environment.channel_loader import save_episode, load_episode, EpisodeLoader

class EpisodeBank(dict):
    """Own optional lazy HDF5 handles for every split; explicitly close after use."""

    def __init__(self):
        super().__init__({k: [] for k in ('train', 'validation', 'test')})
        self.loaders = []

    def close(self):
        for loader in self.loaders:
            loader.close()
        self.loaders.clear()

def read_bank(root, lazy=False, splits=None):
    root = Path(root)
    bank = EpisodeBank()
    requested = set(('train', 'validation', 'test') if splits is None else splits)
    if not requested or not requested.issubset(bank):
        raise ValueError('Unknown/empty split filter')
    manifest_path = root / 'manifest.json'
    if not manifest_path.exists():
        manifest_path = root / 'manifest_matlab.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if isinstance(manifest, dict):
        if 'episodes' in manifest:
            manifest = manifest['episodes']
        elif 'splits' in manifest:
            manifest = [{**row, 'split': split} for split, rows in manifest['splits'].items() for row in rows]
        else:
            raise ValueError('Unknown dataset manifest schema')
    if not manifest:
        raise ValueError('Empty dataset manifest')
    if len({r['episode_id'] for r in manifest}) != len(manifest):
        raise ValueError('Repeated episode ID')
    if len({r['seed'] for r in manifest}) != len(manifest):
        raise ValueError('Dataset seed duplication')
    if len({str((root / r['path']).resolve()) for r in manifest}) != len(manifest):
        raise ValueError('Repeated episode file')
    try:
        for row in manifest:
            if row['split'] not in requested:
                continue
            path = root / row['path']
            if lazy and path.suffix.lower() in ('.h5', '.hdf5'):
                loader = EpisodeLoader(path)
                bank.loaders.append(loader)
                episode = loader.episode
            else:
                episode = load_episode(path)
            if str(episode['episode_id']) != str(row['episode_id']) or int(episode['seed']) != int(row['seed']):
                raise ValueError('Manifest identity differs from episode metadata')
            bank[row['split']].append(episode)
        if any((not bank[split] for split in requested)):
            raise ValueError('Require nonempty requested episode banks')
    except Exception:
        bank.close()
        raise
    return bank
