"""Locked demand data for the primary cases and their paired variants."""
from dataclasses import asdict
import fcntl
import json
from pathlib import Path

import numpy as np

from beer_game.experiments.demand import (
    BUNDLED_DEMAND, LEGACY_VALIDATION_PATHS, demand_hash, file_hash, verify_bundled_sources,
)
from beer_game.experiments.local_supply_auxiliary.data import BASE, SMOKE_SEED
from beer_game.experiments.partner_diagnostics.data import atomic_write, generate_paths, write_json
from beer_game.experiments.train import source_commit

from .cases import CASES, PRIMARY


HORIZON = 100
COUNTS = {'train': 6100, 'validation': 64, 'final': 256, 'reference': 100, 'smoke_eval': 4}
V1 = BASE / 'results/local_supply_auxiliary/splits.json'
V1_RQ1 = BASE / 'results/rq1/learning/locked_protocol.json'
DEMAND_RULES = {
    'basic': 'discrete uniform, both endpoints included',
    'normal': 'rint(N(10, 2**2)), clipped below at zero; ties to even',
    'uniform': 'discrete uniform, both endpoints included',
    'classic': 'exactly one trajectory, 4 for the first four periods and 8 thereafter',
}


def generate(demand, count, horizon, seed):
    rng = np.random.default_rng(seed)
    size = (count, horizon)
    if demand == 'normal':
        return np.maximum(0, np.rint(rng.normal(10, 2, size=size))).astype('<i4')
    if demand == 'classic':
        path = np.full((1, horizon), 8, dtype='<i4')
        path[:, :4] = 4
        return path
    if demand in ('basic', 'uniform'):
        return rng.integers(0, 3 if demand == 'basic' else 9, size=size, dtype='<i4')
    raise ValueError(f'Unknown demand case: {demand}')


def legacy_basic_exclusions(data_dir):
    v1 = json.loads(V1.read_text())
    verify_bundled_sources(data_dir, v1)
    excluded = {
        demand_hash(row[:HORIZON]) for name in BUNDLED_DEMAND
        for row in np.load(data_dir / name, mmap_mode='r', allow_pickle=False)
    }
    rq1 = json.loads(V1_RQ1.read_text())['split_manifest']
    for split in (*v1['splits'].values(), *rq1['splits'].values()):
        excluded.update(row['sha256'] for row in split['paths'])
    excluded.update(generate_paths(2026121201, (256, 64, 64), HORIZON)['sha256'])
    for seed, count in ((2026121208, 256), (SMOKE_SEED, 4)):
        rows = np.random.default_rng(seed).integers(0, 3, size=(count, HORIZON), dtype=np.uint8)
        excluded.update(demand_hash(row) for row in rows)
    return excluded, v1['bundled_sources']


def verify_split(directory, info, data_dir):
    bundled = info.get('bundled')
    path = data_dir / bundled if bundled else directory / info['file']
    if file_hash(path) != info['sha256']:
        raise ValueError(f'Demand checksum mismatch: {path}')
    rows = np.load(path, mmap_mode='r', allow_pickle=False)
    if bundled:
        rows = rows[:-LEGACY_VALIDATION_PATHS, :HORIZON]
    if rows.shape != tuple(info['shape']) or rows.dtype.str != info['dtype']:
        raise ValueError(f'Unexpected demand shape or dtype: {path}')
    return rows


def prepare(root, case_id, data_dir):
    demand = CASES[case_id].demand
    directory = root / demand
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'manifest.json'
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            manifest = json.loads(path.read_text())
            for info in manifest['splits'].values():
                verify_split(directory, info, data_dir)
            return path
        excluded, bundled_hashes = legacy_basic_exclusions(data_dir) if demand == 'basic' else (set(), {})
        manifest = {
            'case': demand, 'horizon': HORIZON, 'source_commit': source_commit(),
            'generator_sha256': file_hash(Path(__file__)),
            'registry_sha256': file_hash(Path(__file__).with_name('cases.py')),
            'numpy': np.__version__, 'rule': DEMAND_RULES[demand],
            'case_configuration': asdict(CASES[demand]),
            'excluded_legacy_paths': len(excluded), 'splits': {},
        }
        if demand == 'basic':
            manifest['v1_manifest_sha256'] = file_hash(V1)
        for i, (name, count) in enumerate(COUNTS.items()):
            seed = 2026121900 + 10 * PRIMARY.index(demand) + i
            if demand == 'basic' and name == 'train':
                basename = BUNDLED_DEMAND[0]
                original = np.load(data_dir / basename, mmap_mode='r', allow_pickle=False)
                rows = original[:-LEGACY_VALIDATION_PATHS, :HORIZON]
                info = {'bundled': basename, 'sha256': bundled_hashes[basename], 'seed': None,
                        'excluded_legacy_validation_tail': LEGACY_VALIDATION_PATHS}
            else:
                rows = generate(demand, count, HORIZON, seed)
                if demand != 'classic':
                    hashes = {demand_hash(row) if demand == 'basic' else row.tobytes() for row in rows}
                    if len(hashes) != len(rows) or hashes & excluded:
                        raise ValueError(f'Overlapping {demand} paths in {name}')
                    excluded.update(hashes)
                file = directory / f'{name}.npy'
                atomic_write(file, lambda stream: np.save(stream, rows, allow_pickle=False), binary=True)
                info = {'file': file.name, 'sha256': file_hash(file),
                        'seed': None if demand == 'classic' else seed}
            manifest['splits'][name] = {**info, 'shape': list(rows.shape), 'dtype': rows.dtype.str}
        write_json(path, manifest)
        return path


def load(manifest_path, name, data_dir):
    manifest = json.loads(manifest_path.read_text())
    return verify_split(manifest_path.parent, manifest['splits'][name], data_dir)
