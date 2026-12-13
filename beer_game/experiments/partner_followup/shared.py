"""Read-only checkpoint and artifact access for the follow-up analyses."""
from argparse import Namespace
from contextlib import contextmanager
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from beer_game.evaluation.summarize import validation_costs
from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import atomic_write, write_json
from beer_game.simulator.layout import WAREHOUSE
from beer_game.simulator.warehouse import WarehouseGame

SEED = 2026121201
TIMES = (12, 44, 76)
MIXED_SEEDS = (4, 5, 6, 7, 8)


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def checkpoint_record(path, model, seed):
    saved = json.loads((path / 'config.json').read_text())
    run = saved['run']
    if (run['model'], run['seed'], run['partners'], run['validation_only']) != (model, seed, 'mixed', True):
        raise ValueError(f'Unexpected checkpoint configuration: {path}')
    scores = validation_costs(path, run)
    episode = min(scores, key=scores.get)
    summary = json.loads((path / 'summary.json').read_text())
    if episode != summary['best_episode']:
        raise ValueError(f'Checkpoint does not match validation selection: {path}')
    files = [path / name for name in ('config.json', 'summary.json', 'validation.csv', 'best.index')]
    files.extend(sorted(path.glob('best.data-*')))
    if len(files) < 5:
        raise FileNotFoundError(f'{path}/best.data-*')
    return {'directory': str(path), 'model': model, 'seed': seed, 'episode': episode,
            'validation_cost': scores[episode], 'sha256': {p.name: file_hash(p) for p in files}}


@contextmanager
def frozen_brain(path, threads):
    config = json.loads((path / 'config.json').read_text())['simulator']
    with TemporaryDirectory() as scratch:
        game = WarehouseGame(Namespace(**{**config, 'model_dir': scratch, 'number_cpu_active': threads}))
        brain = game.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, str(path.resolve() / 'best'))
            yield brain
        finally:
            brain.train_writer.close()
            brain.session.close()


def greedy(brain):
    def choose(history):
        scores = brain.session.run(brain.QValue, {brain.stateInput: history})
        return scores.argmax(axis=1)
    return choose


def lock_run(path, settings):
    record = {'settings': settings, 'packages': {p: version(p) for p in
                                                  ('numpy', 'scipy', 'scikit-learn', 'tensorflow')}}
    if path.is_file():
        if json.loads(path.read_text()) != json.loads(json.dumps(record)):
            raise ValueError(f'Resume configuration differs: {path}')
    else:
        write_json(path, record)


def write_table(path, rows):
    import csv

    def emit(file):
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, emit)


def file_records(paths, root):
    return {str(path.relative_to(root)): file_hash(path) for path in sorted(paths)}
