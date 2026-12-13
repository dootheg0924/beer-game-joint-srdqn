"""Lock the archived checkpoints and independent snapshot collection paths."""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from beer_game.experiments.demand import BUNDLED_DEMAND, demand_hash, file_hash, load_split
from beer_game.experiments.local_supply_auxiliary.data import SMOKE_SEED
from beer_game.experiments.partner_diagnostics.data import atomic_write, generate_paths
from beer_game.experiments.partner_followup.robustness import warm_paths
from beer_game.experiments.supply_when_where.inputs import checkpoint_manifest, immutable

BASE = Path(__file__).resolve().parents[3]
ORIGINAL = tuple(range(4, 9))
METHODS = ('mixed', 'supply_matched', 'supply_joint', 'supply_detached')
DEMAND_SEED = 2026121301
COLLECTORS = ('supply_matched', 'supply_joint')
TIMES = (12, 44, 76)
B_PATHS, C_PATHS, SENS_PATHS = 32, 8, 2
HORIZON, DRAWS, MC_SEED = 24, 256, 2026121302


def prepare(args):
    original = checkpoint_manifest(args.prior)
    immutable(args.root / 'original_checkpoints.json', original)
    supply = args.prior / 'splits'
    archived, sources = set(), {}

    def add(name, paths):
        digests = {demand_hash(row) for row in paths}
        archived.update(digests)
        sources[name] = len(digests)

    old_split = json.loads((supply / 'manifest.json').read_text())
    for name in BUNDLED_DEMAND:
        file = args.data / name
        assert file_hash(file) == old_split['bundled_sources'][name]
        paths = np.load(file, mmap_mode='r', allow_pickle=False)
        add(name, paths[:, :100])
    for name in ('final', 'validation'):
        add(f'local_supply_{name}', load_split(supply, name))
    rq1 = json.loads((BASE / 'results/rq1/learning/locked_protocol.json').read_text())['split_manifest']
    for name, split in rq1['splits'].items():
        digests = {row['sha256'] for row in split['paths']}
        archived.update(digests)
        sources[f'rq1_{name}'] = len(digests)
    diagnostic = generate_paths(2026121201, (256, 64, 64), 100)
    prior_diagnostics = BASE / 'logs/partner_diagnostics'
    for file in sorted(prior_diagnostics.glob('*/paths.npz')):
        with np.load(file, allow_pickle=False) as archive:
            rows = archive['demand']
            if rows.shape[1] >= 100:
                add(f'diagnostics_{file.parent.name}', rows[:, :100])
    add('diagnostics_main', diagnostic['demand'])
    warm = warm_paths(diagnostic)['demand']
    add('followup_warm_all_100_period_windows',
        (row[t:t + 100] for row in warm for t in range(warm.shape[1] - 99)))
    for label, seed, count in (('retired_final', 2026121208, 256), ('auxiliary_smoke', SMOKE_SEED, 4)):
        add(label, np.random.default_rng(seed).integers(0, 3, (count, 100), dtype=np.uint8))
    switch = json.loads((BASE / 'results/supply_when_where/demand_manifest.json').read_text())
    archived.update(row['sha256'] for row in switch['paths'])
    sources['switching'] = len(switch['paths'])

    demand = np.random.default_rng(DEMAND_SEED).integers(0, 3, (256, 100), dtype=np.uint8)
    hashes = [demand_hash(row) for row in demand]
    if len(set(hashes)) != 256 or set(hashes) & archived:
        raise ValueError('New test demand overlaps previous data')
    path = args.root / 'demand.npy'
    if path.is_file():
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), demand)
    else:
        atomic_write(path, lambda f: np.save(f, demand, allow_pickle=False), binary=True)
    immutable(args.root / 'demand_manifest.json', {
        'seed': DEMAND_SEED, 'array_sha256': file_hash(path), 'prior_unique_paths': len(archived),
        'excluded': sources, 'paths': [{'id': i, 'sha256': h} for i, h in enumerate(hashes)],
        'old_split_sha256': file_hash(supply / 'manifest.json'), 'horizon': 100,
        'distribution': 'iid discrete uniform {0,1,2}'})
    immutable(args.root / 'design.json', {
        'methods': METHODS, 'original_seeds': ORIGINAL, 'collectors': COLLECTORS,
        'times': TIMES, 'policy_paths': B_PATHS, 'mc_paths': C_PATHS, 'sensitivity_paths': SENS_PATHS,
        'mc_horizon': HORIZON, 'draws': DRAWS, 'mc_seed': MC_SEED,
        'original_checkpoints_sha256': file_hash(args.root / 'original_checkpoints.json'),
        'versions': {name: version(name) for name in ('numpy', 'tensorflow', 'scipy', 'matplotlib')}})


def read_demand(root):
    path = root / 'demand.npy'
    lock = json.loads((root / 'demand_manifest.json').read_text())
    if file_hash(path) != lock['array_sha256']:
        raise ValueError('New demand changed after locking')
    return np.load(path, allow_pickle=False)


def records_for(args, seed):
    path = args.root / 'original_checkpoints.json'
    rows = json.loads(path.read_text())['cases']
    return {method: rows[f'{method}-s{seed}'] for method in METHODS}
