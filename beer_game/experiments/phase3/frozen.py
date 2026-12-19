"""Read-only checkpoint access and verification of the calibrated Mixed control."""
from argparse import Namespace
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from beer_game.experiments.calibration.data import inputs
from beer_game.experiments.demand import file_hash
from beer_game.experiments.local_supply_auxiliary.train import COMMON
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.phase2.cases import simulator_config
from beer_game.experiments.phase2.runs import checkpoint_hashes, policy_config
from beer_game.simulator.layout import WAREHOUSE

from .evaluate import validation
from .model import PredictiveGame
from .train import ENV_KEYS, paths_for


def read(path):
    return json.loads(path.read_text())


@contextmanager
def restore(run, *, name=None, checkpoint='best'):
    metadata = read(run / 'run.json')
    saved = read(run / 'summary.json')
    spec = metadata['lock']
    phase25 = 'checkpoint' in saved
    label = name or spec.get('variant', 'mixed')
    parts = (saved['checkpoint'][checkpoint] if phase25 else
             {'directory': saved[checkpoint], 'sha256': saved['checkpoint_sha256'][checkpoint]})
    weights = run / parts['directory']
    if checkpoint_hashes(weights) != parts['sha256']:
        raise ValueError(f'Checkpoint hashes changed: {weights}')
    with TemporaryDirectory() as temp:
        config = Namespace(**{**spec['simulator'], 'predictive_variant': label, 'model_dir': temp})
        game = PredictiveGame(config)
        brain = game.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, str((weights / 'network').resolve()))
            yield config, brain
        finally:
            brain.train_writer.close()
            brain.session.close()


def verify_mixed_reuse(root, data_dir, phase25, case):
    run = (phase25 / 'warehouse' / case / 'mixed' / 's4').resolve()
    metadata = read(run / 'run.json')
    spec = metadata['lock']
    summary = read(run / 'summary.json')
    state = read(run / 'resume.json')
    train, paths, manifest = inputs(case, root / 'datasets', data_dir)
    if (spec['case'], spec['partners'], spec['stage'], spec['seed'], spec['protocol'],
        spec['data'], summary['current_episode'], spec['environment']) != (
        case, 'mixed', 'warehouse', 4, COMMON, manifest, 5000, {key: os.environ.get(key) for key in ENV_KEYS},
    ):
        raise ValueError('Phase 2.5 evaluation, hyperparameters, or training inputs differ')
    reference_config = simulator_config(case, seed=4, protocol=COMMON, output=run,
                                        policies=policy_config('BBB', WAREHOUSE))
    if json.loads(json.dumps(vars(reference_config))) != spec['simulator']:
        raise ValueError('Phase 2.5 simulator configuration differs')
    base = Path(__file__).resolve().parents[2]
    if any(file_hash(base / file) != digest for file, digest in spec['source_sha256'].items()):
        raise ValueError('Phase 2.5 source checksum mismatch')
    with np.load(run / 'schedule.npz', allow_pickle=False) as saved:
        indices, partners = paths_for(4, len(train))
        np.testing.assert_array_equal(indices, saved['path_id'])
        np.testing.assert_array_equal(partners, saved['partners'])
    points = {p['episode']: p for p in state['curve']}
    if min(state['curve'], key=lambda row: row['physical_100'])['episode'] != state['best_episode']:
        raise ValueError('Phase 2.5 checkpoint selection differs')
    directory = root / 'reuse' / case
    for choice, episode in [('best', state['best_episode']), ('last', 5000)]:
        file = run / 'validation' / f'{episode:05}.npz'
        if file_hash(file) != points[episode]['validation_sha256']:
            raise ValueError(f'Phase 2.5 evaluation checksum mismatch: {file}')
        with restore(run, checkpoint=choice) as (config, brain):
            result = validation(config, paths, brain)
        with np.load(file, allow_pickle=False) as expected:
            for key in expected.files:
                np.testing.assert_array_equal(expected[key], result[key])
    output = {
        'directory': str(run), 'episode': 5000, 'best_episode': state['best_episode'],
        'schedule_sha256': file_hash(run / 'schedule.npz'), 'run_sha256': file_hash(run / 'run.json'),
        'summary_sha256': file_hash(run / 'summary.json'), 'frozen_validation_exact': True,
    }
    write_json(directory / 'mixed-s4.json', output)
    return output
