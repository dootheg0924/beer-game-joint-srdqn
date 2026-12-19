"""Resumable Phase 2.5 training with an immutable exploration schedule."""
from argparse import Namespace
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.local_supply_auxiliary.data import training_schedule
from beer_game.experiments.local_supply_auxiliary.train import COMMON, restore_boundary, save_boundary
from beer_game.experiments.partner_diagnostics.data import write_json, write_npz
from beer_game.experiments.phase2.cases import POLICIES, PRIMARY, simulator_config
from beer_game.experiments.phase2.runs import checkpoint_hashes, policy_config
from beer_game.experiments.phase2.scalar import BenchmarkGame
from beer_game.experiments.train import source_commit
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .data import inputs
from .metrics import CONDITIONS, evaluate


MAX_EPISODES = 60_000
MILESTONES = (1000, 5000, 10_000, 20_000, 60_000)
PARTNERS = ('BBB', 'SSS', 'RRR', 'mixed')


def run_path(root, case, partners, seed):
    return (root / 'warehouse' / case / partners / f's{seed}').resolve()


def fixed_run(case, partners, seed, exploration, interval, manifest, directory):
    protocol = {**COMMON, 'schedule': exploration, 'validate_every': interval}
    policies = policy_config('BBB' if partners == 'mixed' else partners, WAREHOUSE)
    simulator = simulator_config(case, seed=seed, protocol=protocol, policies=policies, output=directory)
    base = Path(__file__).resolve().parents[2]
    files = [
        path for folder in (
            base / 'simulator', base / 'models', base / 'experiments/phase2',
            base / 'experiments/calibration', base / 'experiments/local_supply_auxiliary',
        ) for path in folder.glob('*.py') if path.name not in ('report.py', 'verify.py', '__main__.py')
    ]
    metadata = {
        'case': case, 'partners': partners, 'seed': seed, 'stage': 'warehouse', 'max_episodes': MAX_EPISODES,
        'protocol': protocol, 'simulator': vars(simulator), 'data': manifest,
        'source_sha256': {str(p.relative_to(base)): file_hash(p) for p in sorted(files)},
        'dependencies': {name: importlib.metadata.version(name) for name in ('numpy', 'tensorflow')},
        'environment': {name: os.environ.get(name) for name in (
            'CUDA_VISIBLE_DEVICES', 'TF_ENABLE_ONEDNN_OPTS', 'OPENBLAS_NUM_THREADS',
            'TF_NUM_INTEROP_THREADS', 'OMP_NUM_THREADS')},
    }
    return json.loads(json.dumps(metadata))


def consume(root, data_dir, case, partners, seed, stop, *, exploration=5000, interval=200):
    if case not in PRIMARY or partners not in PARTNERS or seed < 0:
        raise ValueError('Unsupported case, partners or seed')
    if not 50 <= stop <= MAX_EPISODES or not 1 <= exploration <= MAX_EPISODES or interval < 1:
        raise ValueError('Require a budget of 50–60000 episodes, exploration > 0 and validation interval > 0')
    directory = run_path(root, case, partners, seed)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        train, validation, manifest = inputs(case, root / 'datasets', data_dir)
        lock = fixed_run(case, partners, seed, exploration, interval, manifest, directory)
        metadata = directory / 'run.json'
        if metadata.exists():
            if json.loads(metadata.read_text())['lock'] != lock:
                raise ValueError(f'Data, source or training settings differ from {metadata}')
        else:
            write_json(metadata, {'source_commit': source_commit(), 'lock': lock})
        path_ids, draws = training_schedule(len(train), seed, MAX_EPISODES)
        assignments = np.asarray(COMBINATIONS)[draws] if partners == 'mixed' else np.repeat(partners, MAX_EPISODES)
        schedule = directory / 'schedule.npz'
        if not schedule.exists():
            write_npz(schedule, path_id=path_ids, partners=assignments)
        else:
            with np.load(schedule, allow_pickle=False) as prior:
                np.testing.assert_array_equal(prior['path_id'], path_ids)
                np.testing.assert_array_equal(prior['partners'], assignments)
        path = directory / 'resume.json'
        state = json.loads(path.read_text()) if path.exists() else {
            'episode': 0, 'curve': [], 'seconds': 0., 'validation_cost': None,
        }
        if state['episode'] >= stop:
            return state['curve'][-1]
        game = BenchmarkGame(Namespace(**lock['simulator']))
        brain = game.players[WAREHOUSE].brain
        try:
            if state['episode']:
                restore_boundary(directory, game, brain, state)
            prior_seconds = state['seconds']
            start = time.monotonic()
            for episode in range(state['episode'] + 1, stop + 1):
                for player, policy in zip(game.players, policy_config(assignments[episode - 1], WAREHOUSE), strict=True):
                    player.compTypeTrain = player.compTypeTest = POLICIES[policy]
                game.partner_seed = (seed, episode)
                game.playGame(train[path_ids[episode - 1]], 'train')
                if episode % interval and episode not in MILESTONES and episode != stop:
                    continue
                if not brain.timeStep:
                    continue
                result = evaluate(game.config, validation, brain)
                scope = COMBINATIONS if partners == 'mixed' else (partners,)
                physical = result['physical_100']
                cost = float(physical[np.isin(result['partners'], scope)].mean())
                if not np.isfinite(cost) or not np.isfinite(brain.loss_window).all():
                    raise FloatingPointError(f'Non-finite cost or objective at episode {episode}')
                improved = state['validation_cost'] is None or cost < state['validation_cost']
                if improved:
                    state.update(best_episode=episode, validation_cost=cost)
                elapsed = prior_seconds + (time.monotonic() - start)
                archive = directory / 'validation' / f'{episode:05}.npz'
                write_npz(archive, **result)
                row = {
                    'episode': episode, 'interactions': game.totIterPlayed, 'updates': brain.timeStep,
                    'physical_100': cost, 'seconds': elapsed, 'epsilon': brain.epsilon,
                    'learning_rate': float(brain.session.run(brain.learning_rate)), 'target_syncs': brain.syncs,
                    'mean_td_loss': float(brain.loss_window[1] / brain.loss_window[0]),
                    'validation_sha256': file_hash(archive),
                }
                brain.loss_window.fill(0)
                state.update(episode=episode, updates=brain.timeStep, interactions=game.totIterPlayed,
                             seconds=elapsed)
                state['curve'].append(row)
                save_boundary(directory, game, brain, state, improved)
                print(f'{case}/{partners}/s{seed} ep={episode} cost={cost:.4f} '
                      f'epsilon={brain.epsilon:.4f} seconds={elapsed:.0f}', flush=True)
            write_json(directory / 'summary.json', {
                'current_episode': state['episode'], 'best_episode': state['best_episode'],
                'checkpoint': {name: {'directory': state[name], 'sha256': checkpoint_hashes(directory / state[name])}
                               for name in ('best', 'last')},
                'schedule_sha256': file_hash(schedule),
            })
            return state['curve'][-1]
        finally:
            brain.train_writer.close()
            brain.session.close()
