"""Validation-selected Phase 2 training and frozen evaluation."""
from argparse import Namespace
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.local_supply_auxiliary.data import training_schedule
from beer_game.experiments.local_supply_auxiliary.model import METHODS
from beer_game.experiments.local_supply_auxiliary.train import (
    COMMON, SMOKE, code_hashes, restore_boundary, save_boundary,
)
from beer_game.experiments.partner_diagnostics.data import write_json, write_npz
from beer_game.experiments.train import source_commit
from beer_game.simulator.layout import COMBINATIONS, STAGES, WAREHOUSE

from .batched import evaluate
from .cases import CASES, POLICIES, simulator_config
from .datasets import load
from .scalar import BenchmarkGame, evaluation_partner_seed


LITERATURE = ('BBB', 'SSS', 'RRR')


def run_spec(case, track, method, partner, role, seed, episodes, smoke=False):
    if track == 'auxiliary':
        if partner != 'mixed' or role != WAREHOUSE or CASES[case].current_receipt:
            raise ValueError('Auxiliary requires Warehouse, mixed partners, and previous-receipt timing')
        conditions = COMBINATIONS
    elif track == 'literature':
        if method != 'mixed' or partner not in LITERATURE:
            raise ValueError('Literature requires SRDQN and one of BBB, SSS, RRR')
        conditions = (partner,)
    else:
        raise ValueError(f'Unknown track: {track}')
    if method not in METHODS or not 0 <= role < len(STAGES) or seed < 0:
        raise ValueError('Unsupported method, role or seed')
    protocol = SMOKE.copy() if smoke else COMMON.copy()
    budget = SMOKE['schedule'] if smoke else episodes
    if budget * protocol['horizon'] < protocol['warmup'] or budget > protocol['schedule']:
        raise ValueError('Episode budget must reach replay warmup and stay within the fixed schedule')
    return {'case': case, 'track': track, 'method': method, 'partner': partner, 'role': role,
            'seed': seed, 'episodes': budget, 'smoke': smoke, 'conditions': list(conditions),
            'protocol': protocol}


def run_directory(root, spec):
    profile = 'smoke' if spec['smoke'] else f'episodes-{spec["episodes"]}'
    return (root / spec['track'] / spec['case'] / STAGES[spec['role']] / spec['partner']
            / profile / f'{spec["method"]}-s{spec["seed"]}')


def policy_config(partners, role):
    return tuple(partners[:role] + 'L' + partners[role:])


def lock_run(directory, spec, manifest):
    source = Path(__file__).parent
    implementation = code_hashes() | {
        f'beer_game/experiments/phase2/{path.name}': file_hash(path) for path in sorted(source.glob('*.py'))
    }
    lock = {
        'settings': spec, 'demand_manifest_sha256': file_hash(manifest),
        'source_sha256': implementation,
        'versions': {name: importlib.metadata.version(name) for name in ('numpy', 'tensorflow')},
        'environment': {name: os.environ.get(name) for name in (
            'CUDA_VISIBLE_DEVICES', 'TF_ENABLE_ONEDNN_OPTS', 'TF_NUM_INTEROP_THREADS',
            'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')},
    }
    path = directory / 'run.json'
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved['lock'] != lock:
            raise ValueError(f'Training configuration, data or source differs from {path}')
        return saved['simulator']
    config = simulator_config(spec['case'], method=spec['method'], seed=spec['seed'],
                              protocol=spec['protocol'], role=spec['role'], output=directory,
                              policies=policy_config(spec['conditions'][0], spec['role']))
    write_json(path, {'lock': lock, 'source_commit': source_commit(), 'simulator': vars(config)})
    return vars(config)


def train(directory, spec, manifest, data_dir):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        simulator = lock_run(directory, spec, manifest)
        summary = directory / 'summary.json'
        if summary.is_file():
            return json.loads(summary.read_text())
        state_path = directory / 'resume.json'
        state = json.loads(state_path.read_text()) if state_path.is_file() else {
            'episode': 0, 'validation_cost': None,
        }
        protocol, role = spec['protocol'], spec['role']
        horizon, budget = protocol['horizon'], spec['episodes']
        training = load(manifest, 'train', data_dir)
        validation = load(manifest, 'validation', data_dir)[:protocol['validation_paths'], :horizon]
        path_ids, draws = training_schedule(len(training), spec['seed'], budget)
        partners = (np.asarray(COMBINATIONS)[draws] if spec['partner'] == 'mixed'
                    else np.repeat(spec['partner'], budget))
        write_npz(directory / 'schedule.npz', path_id=path_ids, partners=partners,
                  random_partner_seed=np.column_stack((np.full(budget, spec['seed']), np.arange(1, budget + 1))))
        game = BenchmarkGame(Namespace(**simulator))
        brain = game.players[role].brain
        try:
            if state['episode']:
                restore_boundary(directory, game, brain, state)
            for episode in range(state['episode'] + 1, budget + 1):
                for player, label in zip(game.players, policy_config(partners[episode - 1], role), strict=True):
                    player.compTypeTrain = player.compTypeTest = POLICIES[label]
                game.partner_seed = (spec['seed'], episode)
                game.playGame(training[path_ids[episode - 1], :horizon], 'train')
                if (episode % protocol['validate_every'] == 0 or episode == budget) and brain.timeStep:
                    result = evaluate(game.config, validation, spec['conditions'], role, brain)
                    cost = float(result['cost'].mean())
                    write_npz(directory / 'validation' / f'{episode:05}.npz', **result)
                    if not np.isfinite(brain.loss_window).all():
                        raise FloatingPointError(f'Non-finite optimizer diagnostics at episode {episode}')
                    improved = state['validation_cost'] is None or cost < state['validation_cost']
                    if improved:
                        state.update(best_episode=episode, validation_cost=cost)
                    state.update(episode=episode, updates=brain.timeStep, interactions=game.totIterPlayed)
                    save_boundary(directory, game, brain, state, improved)
                    print(f'{spec["case"]}/{spec["track"]}/{spec["partner"]}/{directory.name} '
                          f'episode={episode} cost={cost:.4f} updates={brain.timeStep}', flush=True)
            if state['episode'] != budget:
                raise RuntimeError('Training produced no completed, validation-selected checkpoint')
            result = {key: state[key] for key in (
                'episode', 'updates', 'interactions', 'best_episode', 'best', 'last', 'validation_cost',
                'syncs', 'valid_samples', 'normalizer_samples',
            )}
            result.update(brain.parameter_counts())
            result['schedule_sha256'] = file_hash(directory / 'schedule.npz')
            result['checkpoint_sha256'] = {
                version: checkpoint_hashes(directory / result[version]) for version in ('best', 'last')
            }
            write_json(summary, result)
            return result
        finally:
            brain.train_writer.close()
            brain.session.close()


def checkpoint_hashes(directory):
    paths = sorted(directory.glob('network.*'))
    if not any(path.suffix == '.index' for path in paths) or len(paths) < 2:
        raise FileNotFoundError(f'Incomplete TensorFlow checkpoint: {directory}')
    return {path.name: file_hash(path) for path in paths}


def evaluate_run(directory, manifest, data_dir, split, checkpoint='best', conditions=None):
    saved = json.loads((directory / 'run.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    if saved['lock']['demand_manifest_sha256'] != file_hash(manifest):
        raise ValueError('Evaluation data differs from the locked run manifest')
    spec = saved['lock']['settings']
    if spec['smoke'] and split == 'final':
        raise ValueError('Use a full-horizon checkpoint for the final benchmark')
    if conditions is None:
        conditions = spec['conditions']
    if not conditions or any(len(label) != 3 or set(label) - set('BSR') for label in conditions):
        raise ValueError('Each evaluation condition must contain three B/S/R partner labels')
    horizon = spec['protocol']['horizon']
    weights = (directory / summary[checkpoint]).resolve()
    if checkpoint_hashes(weights) != summary['checkpoint_sha256'][checkpoint]:
        raise ValueError('Checkpoint files differ from the validation lock')
    demand = load(manifest, split, data_dir)[:, :horizon]
    role = spec['role']
    with TemporaryDirectory() as scratch:
        config = Namespace(**{**saved['simulator'], 'model_dir': scratch})
        game = BenchmarkGame(config)
        brain = game.players[role].brain
        try:
            brain.saver.restore(brain.session, str(weights / 'network'))
            result = evaluate(config, demand, conditions, role, brain, capture=True)
            game.partner_seed = evaluation_partner_seed(0)
            for i, label in enumerate(conditions):
                for player, policy in zip(game.players, policy_config(label, role), strict=True):
                    player.compTypeTest = POLICIES[policy]
                game.playGame(demand[0], 'test')
                np.testing.assert_array_equal(game.episode_cost / horizon,
                                              result['stage_cost'][i * len(demand)])
        finally:
            brain.train_writer.close()
            brain.session.close()
    episode = summary['best_episode' if checkpoint == 'best' else 'episode']
    write_npz(directory / 'evaluation' / f'{split}-{checkpoint}-{"_".join(conditions)}.npz',
              **result, checkpoint_episode=episode, demand_manifest_sha256=file_hash(manifest))
    return {
        'episodes': int(result['cost'].size), 'cost': float(result['cost'].mean()),
        'checkpoint_episode': episode, 'scalar_cases_checked': len(conditions),
        'by_partner': {label: float(result['cost'][result['partners'] == label].mean()) for label in conditions},
        'valid_targets': result['mask'].sum(axis=0).tolist() if 'mask' in result else None,
    }
