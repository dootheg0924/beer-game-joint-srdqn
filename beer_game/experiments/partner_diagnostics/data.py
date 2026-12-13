"""Demand-path splits and Warehouse decision-time trajectory collection."""
from dataclasses import fields
import csv
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from beer_game.experiments.demand import demand_hash
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE
from .simulation import Simulation, Snapshot, sterman_flags

SPLITS = ('train', 'validation', 'test')
BEHAVIORS = ('base_stock', 'mixed')
HISTORY_LENGTHS = (1, 3, 5, 10, 20, 40)


def atomic_write(path, writer, *, binary=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode='wb' if binary else 'w',
                            encoding=None if binary else 'utf-8', newline=None if binary else '',
                            delete=False) as file:
        temp = Path(file.name)
        try:
            writer(file)
            file.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_npz(path, **arrays):
    atomic_write(path, lambda file: np.savez_compressed(file, **arrays), binary=True)


def write_json(path, obj):
    atomic_write(path, lambda file: file.write(json.dumps(obj, indent=2, sort_keys=True) + '\n'))


def write_csv(path, rows):
    def emit(file):
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, emit)


def derived_seed(seed, *coordinates):
    return int(np.random.SeedSequence([seed, *coordinates]).generate_state(1, dtype=np.uint64)[0])


def generate_paths(seed, counts, horizon, exclude=()):
    n = sum(counts)
    seeds = np.array([derived_seed(seed, 0, i) for i in range(n)], dtype=np.uint64)
    paths = np.stack([np.random.default_rng(s).integers(0, 3, size=horizon, dtype=np.uint8) for s in seeds])
    hashes = np.array([demand_hash(path) for path in paths])
    if len(set(hashes)) != n or set(hashes).intersection(exclude):
        raise ValueError('Demand paths overlap within this experiment or with the excluded data')
    return {'demand_path_id': np.arange(n), 'seed': seeds, 'demand': paths, 'sha256': hashes,
            'split': np.repeat(SPLITS, counts)}


def episode_metadata(paths, behavior):
    case = np.tile(np.arange(len(COMBINATIONS)), len(paths['demand']))
    path = np.repeat(paths['demand_path_id'], len(COMBINATIONS))
    return {'episode_id': path * 16 + BEHAVIORS.index(behavior) * 8 + case,
            'demand_path_id': path, 'seed': paths['seed'][path], 'split': paths['split'][path],
            'partner_combination': np.array(COMBINATIONS)[case],
            'warehouse_behavior_policy': np.full(len(path), behavior)}


def collect(rules, paths, behavior, mixed_action, times):
    """Every path is crossed with all combinations, under one label-blind Warehouse policy."""
    metadata = episode_metadata(paths, behavior)
    path_ids = metadata['demand_path_id']
    demand = paths['demand'][path_ids].T
    events = rules.lead_events(len(demand), metadata['seed'])
    sim = Simulation.start(rules, demand, events, sterman_flags(metadata['partner_combination']))
    observations = np.empty((len(path_ids), len(demand), 5), dtype=np.float32)
    warehouse_orders = np.empty(observations.shape[:2], dtype=np.int16)
    snapshot_arrays = {}
    test_paths = np.flatnonzero(paths['split'] == 'test')
    for t in range(len(demand)):
        observations[:, t] = sim.history[:, -1]
        if t in times:
            # Complementary combinations keep every label balanced within each path.
            combo = (np.arange(len(test_paths)) + times.index(t)) % 4
            lanes = (test_paths[:, None] * 8 + np.column_stack((combo, 7 - combo))).ravel()
            snapshot = sim.snapshot(lanes)
            columns = {key: value[lanes] for key, value in metadata.items()}
            columns.update(time_step=np.full(len(lanes), t),
                           snapshot_id=columns['episode_id'] * len(demand) + t,
                           current_demand=demand[t, lanes])
            for field in fields(Snapshot):
                if field.name != 'time':
                    columns[field.name] = getattr(snapshot, field.name)
            snapshot_arrays[t] = columns
        warehouse_orders[:, t] = sim.step(mixed_action).order[WAREHOUSE]
    targets = {f'{partner}_label_b': labels(metadata['partner_combination'], partner)
               for partner in ('retailer', 'distributor')}
    return {**metadata, **targets, 'observations': observations, 'warehouse_orders': warehouse_orders}, snapshot_arrays


def features(observations, history_length, stride=1):
    """Local observations only, with first-row padding and past-to-present columns."""
    t = np.arange(0, observations.shape[1], stride)
    lags = np.arange(history_length - 1, -1, -1)
    indexes = np.maximum(0, t[:, None] - lags)
    return observations[:, indexes].reshape(-1, history_length * observations.shape[-1])


def labels(combinations, partner):
    index = {'retailer': 0, 'distributor': 1}[partner]
    return np.fromiter((combo[index] == 'B' for combo in combinations), dtype=np.int8, count=len(combinations))
