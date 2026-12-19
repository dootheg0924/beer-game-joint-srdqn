"""Independent, trajectory-blocked Basic data for frozen representation probes."""
import json
from pathlib import Path

import numpy as np

from beer_game.experiments.calibration.data import inputs
from beer_game.experiments.calibration.metrics import LEGACY_SCALE
from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_json, write_npz
from beer_game.experiments.phase2.batched import BatchGame
from beer_game.experiments.phase2.cases import simulator_config
from beer_game.experiments.phase2.datasets import generate
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE


SPLITS = {'train': (2026123001, 8), 'validation': (2026123002, 4), 'evaluation': (2026123003, 4)}
BEHAVIORS = 'BSR'


def collect(config, demand, partners, behaviors, seeds):
    periods = demand.shape[1]
    labels = [p[0] + b + p[1:] for p, b in zip(partners, behaviors, strict=True)]
    game = BatchGame(config, demand.T, labels, seeds)
    n = len(demand)
    history = np.repeat(game.observe()[:, WAREHOUSE, None, :], config.multPerdInpt, axis=1)
    histories = [history.copy()]
    receipts = np.empty((n, periods), dtype=np.float32)
    cost = np.empty((n, periods))
    discounted = np.zeros((n, 4))
    actions = np.full((n, periods), -1, dtype=np.int16)
    for lane, sequence in game.random_indices.items():
        actions[lane] = sequence[:, WAREHOUSE]
    for t in range(periods):
        step = game.step()
        receipts[:, t] = step.receipt[:, WAREHOUSE]
        cost[:, t] = step.cost[:, WAREHOUSE]
        discounted = config.gamma * discounted - step.cost / LEGACY_SCALE
        history[:, :-1] = history[:, 1:]
        history[:, -1] = game.observe()[:, WAREHOUSE]
        histories.append(history.copy())
    rewards = -cost / LEGACY_SCALE
    if config.ifUsedistTotReward:
        adjustment = (config.distCoeff * (discounted.sum(axis=1) + .1 - discounted[:, WAREHOUSE])
                      / ((config.NoAgent - 1) * periods))
        rewards += adjustment[:, None]
    return {'history': np.stack(histories, axis=1), 'receipts': receipts, 'action_index': actions,
            'reward': rewards, 'partners': np.asarray(partners), 'behavior': np.asarray(behaviors),
            'demand': demand, 'random_seeds': np.asarray(seeds, dtype=np.int64)}


def build(root, data_dir):
    target = root / 'probe_data'
    target.mkdir(parents=True, exist_ok=True)
    path = target / 'manifest.json'
    if path.exists():
        manifest = json.loads(path.read_text())
        for split, info in manifest['splits'].items():
            if file_hash(target / f'{split}.npz') != info['sha256']:
                raise ValueError('Common probe data checksum mismatch')
        return path
    training, policy_validation, manifest = inputs('basic', root / 'datasets', data_dir)
    excluded = {np.asarray(row[:100], dtype='<i4').tobytes() for row in training}
    excluded.update(row[:100].tobytes() for row in policy_validation)
    metadata = {'case': 'basic', 'horizon': 100, 'warehouse_behavior': list(BEHAVIORS),
                'generator_sha256': file_hash(Path(__file__)), 'policy_data': manifest, 'splits': {}}
    config = simulator_config('basic')
    for split, (seed, repeats) in SPLITS.items():
        partners = np.repeat(COMBINATIONS, repeats * len(BEHAVIORS))
        behaviors = np.tile(np.repeat(list(BEHAVIORS), repeats), len(COMBINATIONS))
        demand = generate('basic', len(partners), 100, seed)
        fingerprints = {row.tobytes() for row in demand}
        if len(fingerprints) != len(partners) or fingerprints & excluded:
            raise ValueError(f'Overlapping demand paths in probe {split}')
        excluded.update(fingerprints)
        seeds = [(seed, lane) for lane in range(len(partners))]
        arrays = collect(config, demand, partners, behaviors, seeds)
        archive = target / f'{split}.npz'
        write_npz(archive, **arrays)
        metadata['splits'][split] = {'seed': seed, 'trajectories': len(partners), 'sha256': file_hash(archive)}
    write_json(path, metadata)
    return path
