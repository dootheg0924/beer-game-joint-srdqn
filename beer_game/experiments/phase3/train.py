"""Locked Phase 3 training and episode-boundary restart."""
from argparse import Namespace
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np

from beer_game.experiments.calibration.data import inputs
from beer_game.experiments.calibration.train import MAX_EPISODES
from beer_game.experiments.demand import file_hash
from beer_game.experiments.local_supply_auxiliary.data import training_schedule
from beer_game.experiments.local_supply_auxiliary.model import tf
from beer_game.experiments.local_supply_auxiliary.train import (
    COMMON, code_hashes, restore_boundary, save_boundary,
)
from beer_game.experiments.partner_diagnostics.data import write_json, write_npz
from beer_game.experiments.phase2.cases import POLICIES, simulator_config
from beer_game.experiments.phase2.runs import checkpoint_hashes, policy_config
from beer_game.experiments.train import source_commit
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .evaluate import validation
from .model import PredictiveGame
from .targets import variant


ENV_KEYS = ('CUDA_VISIBLE_DEVICES', 'TF_ENABLE_ONEDNN_OPTS', 'OPENBLAS_NUM_THREADS',
            'TF_NUM_INTEROP_THREADS', 'OMP_NUM_THREADS')
SMOKE = {**COMMON, 'schedule': 5000, 'warmup': 32, 'capacity': 160, 'batch': 16,
         'target_interval': 7, 'validate_every': 1, 'validation_paths': 4}


def run_dir(root, case, name, seed, smoke=False):
    profile = 'smoke' if smoke else 'full'
    return (root / profile / case / name / f's{seed}').resolve()


def paths_for(seed, count):
    path_ids, draw = training_schedule(count, seed, MAX_EPISODES)
    return path_ids, np.asarray(COMBINATIONS)[draw]


def configure(directory, case, name, seed, protocol, data):
    spec = variant(name)
    config = simulator_config(case, method=spec.method, seed=seed, protocol=protocol,
                              policies=policy_config('BBB', WAREHOUSE), output=directory)
    config.predictive_variant = name
    source_paths = [Path(__file__).with_name(x) for x in ('train.py', 'evaluate.py', 'model.py', 'targets.py')]
    base = Path(__file__).resolve().parents[2]
    source_paths += [
        base / 'experiments' / relative for relative in (
            'calibration/data.py', 'calibration/metrics.py', 'phase2/batched.py', 'phase2/scalar.py',
            'phase2/cases.py', 'phase2/runs.py', 'phase2/datasets.py',
        )
    ]
    sources = code_hashes() | {str(path.relative_to(base.parent)): file_hash(path) for path in source_paths}
    lock = {
        'case': case, 'variant': name, 'seed': seed, 'latent': spec.latent, 'target': spec.target,
        'windows': spec.windows, 'protocol': protocol, 'data': data, 'simulator': vars(config),
        'environment': {key: os.environ.get(key) for key in ENV_KEYS}, 'source_sha256': sources,
        'versions': {key: importlib.metadata.version(key) for key in ('numpy', 'tensorflow')},
    }
    lock = json.loads(json.dumps(lock))
    metadata = directory / 'run.json'
    if metadata.exists():
        if json.loads(metadata.read_text())['lock'] != lock:
            raise ValueError(f'Source, execution configuration or data differs from {metadata}')
    else:
        write_json(metadata, {'lock': lock, 'source_commit': source_commit()})
    return config


def train(root, data_dir, case, name, seed, stop, *, smoke=False):
    if case not in ('basic', 'normal') or seed < 0 or not (1 if smoke else 50) <= stop <= 5000:
        raise ValueError('Unsupported case, seed or budget')
    protocol = SMOKE if smoke else COMMON
    directory = run_dir(root, case, name, seed, smoke)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        training, demand, manifest = inputs(case, root / 'datasets', data_dir)
        demand = demand[:protocol['validation_paths']]
        config = configure(directory, case, name, seed, protocol, manifest)
        path_ids, labels = paths_for(seed, len(training))
        schedule_path = directory / 'schedule.npz'
        if schedule_path.exists():
            with np.load(schedule_path, allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved['path_id'], path_ids)
                np.testing.assert_array_equal(saved['partners'], labels)
        else:
            write_npz(schedule_path, path_id=path_ids, partners=labels)
        state_path = directory / 'resume.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            'episode': 0, 'curve': [], 'seconds': 0., 'validation_cost': None,
        }
        if state['episode'] >= stop and (directory / 'summary.json').exists():
            return json.loads((directory / 'summary.json').read_text())
        game = PredictiveGame(config)
        brain = game.players[WAREHOUSE].brain
        try:
            if state['episode']:
                restore_boundary(directory, game, brain, state)
            started, previous_seconds = time.monotonic(), state['seconds']
            for episode in range(state['episode'] + 1, stop + 1):
                for player, policy in zip(game.players, policy_config(labels[episode - 1], WAREHOUSE), strict=True):
                    player.compTypeTrain = player.compTypeTest = POLICIES[policy]
                game.partner_seed = (seed, episode)
                game.playGame(training[path_ids[episode - 1]], 'train')
                if episode % protocol['validate_every'] and episode != stop:
                    continue
                result = validation(game.config, demand, brain)
                cost = float(result['physical_100'][result['partners'] != 'RRR'].mean())
                if not np.isfinite(cost) or not np.isfinite(brain.loss_window).all():
                    raise FloatingPointError(f'Non-finite validation cost or objective at {episode}')
                improved = state['validation_cost'] is None or cost < state['validation_cost']
                if improved:
                    state.update(best_episode=episode, validation_cost=cost)
                archive = directory / 'validation' / f'{episode:05}.npz'
                write_npz(archive, **result)
                elapsed = previous_seconds + time.monotonic() - started
                count, td, auxiliary, _ = brain.loss_window
                point = {
                    'episode': episode, 'interactions': game.totIterPlayed, 'updates': brain.timeStep,
                    'physical_100': cost, 'seconds': elapsed, 'epsilon': brain.epsilon,
                    'learning_rate': float(brain.session.run(brain.learning_rate)), 'syncs': brain.syncs,
                    'mean_td_loss': float(td / count) if count else None,
                    'mean_aux_loss': float(auxiliary / count) if count and brain.auxiliary else None,
                    'validation_sha256': file_hash(archive),
                }
                brain.loss_window.fill(0)
                state['curve'].append(point)
                state.update(episode=episode, updates=brain.timeStep, interactions=game.totIterPlayed, seconds=elapsed)
                save_boundary(directory, game, brain, state, improved)
                print(f'{case}/{name}/s{seed} ep={episode} cost={cost:.4f} seconds={elapsed:.0f}', flush=True)
            if state['episode'] < stop:
                raise RuntimeError('Training did not reach the requested budget')
            global_variables = brain.session.graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)
            summary = {
                **{key: state[key] for key in (
                    'episode', 'best_episode', 'updates', 'interactions', 'seconds',
                    'validation_cost', 'best', 'last', 'valid_samples', 'normalizer_samples',
                )},
                **brain.parameter_counts(),
                'training_state_elements': sum(variable.shape.num_elements() for variable in global_variables),
                'schedule_sha256': file_hash(schedule_path),
                'checkpoint_sha256': {name: checkpoint_hashes(directory / state[name]) for name in ('best', 'last')},
            }
            if brain.auxiliary:
                mean, scale = brain.session.run([brain.mean, brain.scale])
                summary.update(normalizer_mean=mean.tolist(), normalizer_scale=scale.tolist())
            write_json(directory / 'summary.json', summary)
            return summary
        finally:
            brain.train_writer.close()
            brain.session.close()
