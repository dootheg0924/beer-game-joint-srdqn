"""Freeze and verify disjoint local supply validation and final paths."""
import json
from pathlib import Path

import numpy as np

from beer_game.experiments.demand import BUNDLED_DEMAND, demand_hash, file_hash, load_split
from beer_game.experiments.partner_diagnostics.data import atomic_write, generate_paths, write_json
from beer_game.experiments.train import source_commit

SPLITS = {'validation': (2026121207, 64), 'final': (2026121210, 256)}
SMOKE_SEED = 2026121209
BASE = Path(__file__).resolve().parents[3]


def create_splits(data_dir, directory):
    if (directory / 'manifest.json').exists():
        for name in SPLITS:
            load_split(directory, name)
        return
    bundled = {}
    disallowed = set()
    counts = {}
    for filename in BUNDLED_DEMAND:
        path = data_dir / filename
        bundled[filename] = file_hash(path)
        demand = np.load(path, mmap_mode='r')
        counts[filename] = len(demand)
        disallowed.update(demand_hash(row[:100]) for row in demand)
    reference = BASE / 'results/rq1/learning/locked_protocol.json'
    rq1 = json.loads(reference.read_text())['split_manifest']
    for name, split in rq1['splits'].items():
        counts[f'rq1_{name}'] = len(split['paths'])
        disallowed.update(path['sha256'] for path in split['paths'])
    partner = generate_paths(2026121201, (256, 64, 64), 100)
    archive = BASE / 'logs/partner_diagnostics/full-64/paths.npz'
    if archive.is_file():
        with np.load(archive, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved['sha256'], partner['sha256'])
    disallowed.update(partner['sha256'])
    counts['partner_diagnostics_and_followup'] = len(partner['sha256'])
    # The follow-up warm evaluation reuses the same 100-period demand suffix.
    for name, seed, count in (('retired_pre_pilot_split', 2026121208, 256), ('smoke_fixture', SMOKE_SEED, 4)):
        rows = np.random.default_rng(seed).integers(0, 3, size=(count, 100), dtype=np.uint8)
        disallowed.update(demand_hash(row) for row in rows)
        counts[name] = count
    manifest = {'horizon': 100, 'bundled_sources': bundled, 'excluded_sources': counts,
                'rq1_manifest_sha256': file_hash(reference), 'excluded_unique': len(disallowed),
                'source_commit': source_commit(), 'generator_sha256': file_hash(Path(__file__)), 'splits': {}}
    for name, (seed, count) in SPLITS.items():
        rng = np.random.default_rng(seed)
        demand = rng.integers(0, 3, size=(count, 100), dtype=np.uint8)
        paths = []
        for i, row in enumerate(demand):
            digest = demand_hash(row)
            if digest in disallowed:
                raise ValueError(f'Overlapping {name} path {i}')
            disallowed.add(digest)
            paths.append({'id': i, 'sha256': digest})
        file = directory / f'{name}.npy'
        atomic_write(file, lambda stream: np.save(stream, demand, allow_pickle=False), binary=True)
        manifest['splits'][name] = {'seed': seed, 'role': name, 'paths': paths,
                                     'array_sha256': file_hash(file)}
    write_json(directory / 'manifest.json', manifest)


def training_schedule(count, seed, budget):
    rng = np.random.default_rng([seed, 1])
    paths = np.concatenate([rng.permutation(count) for _ in range((budget + count - 1) // count)])[:budget]
    partners = np.random.default_rng([seed, 0]).integers(0, 8, size=budget)
    return paths, partners
