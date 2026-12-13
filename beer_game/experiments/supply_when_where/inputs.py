"""Verified frozen checkpoint identities and a disjoint common demand set."""
from argparse import Namespace
from contextlib import contextmanager
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from beer_game.experiments.demand import BUNDLED_DEMAND, demand_hash, file_hash, load_split
from beer_game.experiments.local_supply_auxiliary.data import SMOKE_SEED, SPLITS
from beer_game.experiments.local_supply_auxiliary.model import SupplyGame
from beer_game.experiments.local_supply_auxiliary.report import validated
from beer_game.experiments.partner_diagnostics.data import atomic_write, generate_paths, write_json
from beer_game.experiments.partner_followup.robustness import warm_paths
from beer_game.simulator.layout import WAREHOUSE

from .common import BASE, METHODS, SEEDS, read_npz

DEMAND_SEED = 2026121214
HORIZON = 100
N_PATHS = 256
ROOT = Path(__file__).resolve().parents[3]


def immutable(path, content):
    if path.is_file() and json.loads(path.read_text()) != json.loads(json.dumps(content)):
        raise ValueError(f'Existing lock differs: {path}')
    if not path.exists():
        write_json(path, content)


def checkpoint_manifest(prior):
    local = prior / 'final_selection.json'
    published = ROOT / 'results/local_supply_auxiliary/final_selection.json'
    if file_hash(local) != file_hash(published):
        raise ValueError('Local and published checkpoint locks differ')
    lock = json.loads(local.read_text())
    split = prior / 'splits/manifest.json'
    if file_hash(split) != lock['split_manifest_sha256']:
        raise ValueError('Prior split changed since checkpoint selection')
    records = {}
    for method in METHODS:
        for seed in SEEDS:
            name = f'{method}-s{seed}'
            directory = prior / 'main' / name
            summary, meta, _ = validated(directory, 5000)
            entry = lock['cases'][name]
            prefix = directory / summary['best'] / 'network'
            digests = {p.name: file_hash(p) for p in prefix.parent.glob('network.*')}
            if (entry['episode'] != summary['best_episode'] or entry['weights_sha256'] != digests
                    or entry['summary_sha256'] != file_hash(directory / 'summary.json')
                    or (meta['settings']['method'], meta['settings']['seed']) != (method, seed)
                    or meta['split_sha256'] != lock['split_manifest_sha256']):
                raise ValueError(f'Checkpoint selection mismatch: {name}')
            records[name] = {'method': method, 'training_seed': seed, 'checkpoint': str(prefix),
                             'selection_episode': summary['best_episode'], 'weights_sha256': digests,
                             'config_sha256': file_hash(directory / 'config.json'),
                             'summary_sha256': entry['summary_sha256'],
                             'original_final_sha256': file_hash(directory / 'final.npz'),
                             'validation_cost': summary['validation_cost']}
    return {'base_commit': BASE, 'source_lock_sha256': file_hash(local), 'cases': records}


@contextmanager
def frozen(prior, name, entry, game_class=SupplyGame):
    config_file = prior / 'main' / name / 'config.json'
    if file_hash(config_file) != entry['config_sha256']:
        raise ValueError(f'Checkpoint config changed: {name}')
    prefix = Path(entry['checkpoint'])
    if {p.name: file_hash(p) for p in prefix.parent.glob('network.*')} != entry['weights_sha256']:
        raise ValueError(f'Frozen weights changed: {name}')
    options = json.loads(config_file.read_text())['lock']['settings']['simulator']
    with TemporaryDirectory() as scratch:
        game = game_class(Namespace(**{**options, 'model_dir': scratch}))
        brain = game.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, str(prefix.resolve()))
            yield game, brain
        finally:
            brain.train_writer.close()
            brain.session.close()


def demand_manifest(prior, data_dir, raw):
    disallowed = set()
    sources = {}

    def add(name, hashes):
        values = set(hashes)
        disallowed.update(values)
        sources[name] = len(values)

    supply = json.loads((prior / 'splits/manifest.json').read_text())
    bundled_sha = {}
    for name in BUNDLED_DEMAND:
        dataset = data_dir / name
        bundled_sha[name] = file_hash(dataset)
        if bundled_sha[name] != supply['bundled_sources'][name]:
            raise ValueError(f'Bundled source changed: {dataset}')
        d = np.load(dataset, mmap_mode='r')
        add(name, (demand_hash(row[:HORIZON]) for row in d))
    rq1 = json.loads((ROOT / 'results/rq1/learning/locked_protocol.json').read_text())['split_manifest']
    for prefix, manifest, names in (('rq1', rq1, rq1['splits']), ('local_supply', supply, SPLITS)):
        for name in names:
            add(f'{prefix}_{name}', (r['sha256'] for r in manifest['splits'][name]['paths']))
    for name in SPLITS:
        load_split(prior / 'splits', name)
    diagnostic = generate_paths(2026121201, (256, 64, 64), HORIZON)
    original = ROOT / 'logs/partner_diagnostics/full-64/paths.npz'
    if original.exists():
        np.testing.assert_array_equal(read_npz(original)['sha256'], diagnostic['sha256'])
    add('partner_diagnostics_and_followup', diagnostic['sha256'])
    warm = warm_paths(diagnostic)['demand']
    for i in range(warm.shape[1] - HORIZON + 1):
        add(f'partner_followup_warm_window_{i:02}', (demand_hash(row[i:i + HORIZON]) for row in warm))
    for name, seed, count in (('retired_final', 2026121208, 256), ('supply_smoke', SMOKE_SEED, 4)):
        d = np.random.default_rng(seed).integers(0, 3, size=(count, HORIZON), dtype=np.uint8)
        add(name, (demand_hash(row) for row in d))

    demand = np.random.default_rng(DEMAND_SEED).integers(0, 3, size=(N_PATHS, HORIZON), dtype=np.uint8)
    hashes = [demand_hash(row) for row in demand]
    if len(set(hashes)) != len(hashes) or set(hashes) & disallowed:
        raise ValueError('Overlapping switching evaluation demand')
    file = raw / 'demand.npy'
    if file.exists():
        np.testing.assert_array_equal(np.load(file, allow_pickle=False), demand)
    else:
        atomic_write(file, lambda stream: np.save(stream, demand, allow_pickle=False), binary=True)
    return {'seed': DEMAND_SEED, 'horizon': HORIZON, 'paths': [{'id': i, 'sha256': h} for i, h in enumerate(hashes)],
            'distribution': 'iid discrete uniform {0,1,2}', 'role': 'static trajectory and switching evaluation',
            'array_sha256': file_hash(file), 'excluded_unique_hashes': len(disallowed), 'excluded_sources': sources,
            'bundled_sha256': bundled_sha, 'generator_sha256': file_hash(Path(__file__))}


def prepare(prior, data_dir, raw, summary):
    checkpoint = checkpoint_manifest(prior)
    demand = demand_manifest(prior, data_dir, raw)
    for name, obj in (('checkpoint_manifest', checkpoint), ('demand_manifest', demand)):
        immutable(raw / f'{name}.json', obj)
        immutable(summary / f'{name}.json', obj)
    run = {'base_commit': BASE, 'switch_at': 50, 'warehouse_observation': [
               'backlog', 'on_hand', 'outstanding_orders', 'previous_receipt', 'arrival_order'],
           'history_length': 10, 'lead_times': 'original fixed RQ1', 'policy': 'frozen greedy',
           'simulation_source_sha256': {str(p.relative_to(ROOT)): file_hash(p) for p in (
               Path(__file__).with_name('rollout.py'),
               ROOT / 'beer_game/experiments/partner_diagnostics/simulation.py',
               ROOT / 'beer_game/experiments/local_supply_auxiliary/model.py',
               ROOT / 'beer_game/experiments/local_supply_auxiliary/replay.py')},
           'versions': {name: version(name) for name in ('tensorflow', 'numpy', 'scipy', 'matplotlib')},
           'checkpoint_manifest_sha256': file_hash(raw / 'checkpoint_manifest.json'),
           'demand_manifest_sha256': file_hash(raw / 'demand_manifest.json'),
           'original_final_episode_csv_sha256': file_hash(prior / 'main_final_episodes.csv')}
    immutable(raw / 'run.json', run)
    immutable(summary / 'run.json', run)
