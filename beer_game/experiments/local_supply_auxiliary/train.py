"""Deterministic episode-boundary training, validation, and resume."""
from argparse import Namespace
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import sys
from tempfile import mkdtemp
import time

import numpy as np

from beer_game.experiments.demand import BUNDLED_DEMAND, LEGACY_VALIDATION_PATHS, file_hash, load_split
from beer_game.experiments.partner_diagnostics.data import atomic_write, write_json, write_npz
from beer_game.experiments.train import make_config, source_commit
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .data import BASE, training_schedule
from .evaluate import evaluate
from .model import LOSS_FIELDS, SupplyGame

COMMON = {'horizon': 100, 'schedule': 5000, 'warmup': 5000, 'capacity': 100_000, 'batch': 64,
          'target_interval': 1000, 'learning_rate': .00025, 'validate_every': 200, 'diagnostics_every': 100,
          'checkpoint_every': 200, 'validation_paths': 64, 'threads': 1}
SMOKE = {**COMMON, 'schedule': 8, 'horizon': 16, 'warmup': 32, 'capacity': 75, 'batch': 16,
         'target_interval': 7, 'validate_every': 2, 'diagnostics_every': 2, 'checkpoint_every': 2,
         'validation_paths': 4}


def settings(method, seed, weight, budget, protocol=COMMON):
    config = make_config(Namespace(
        model='mixed', neighbors='both', seed=seed, horizon=protocol['horizon'],
        episodes=protocol['schedule'], output=Path('.'), warmup=protocol['warmup'], replay_size=protocol['capacity'],
        batch_size=protocol['batch'], target_interval=protocol['target_interval'], learning_rate=protocol['learning_rate']))
    config.warehouse_model = method
    config.aux_weight = weight
    config.number_cpu_active = protocol['threads']
    config.INFO_print = False
    return {'method': method, 'seed': seed, 'lambda': weight, 'budget': budget,
            'protocol': protocol, 'simulator': vars(config)}


def code_hashes():
    local = ('data.py', 'evaluate.py', 'model.py', 'replay.py', 'train.py')
    dependencies = ('models/srdqn.py', 'models/agent_model.py', 'simulator/game.py', 'simulator/agent.py',
                    'simulator/config.py', 'simulator/warehouse.py', 'simulator/layout.py', 'experiments/train.py',
                    'experiments/demand.py', 'experiments/partner_diagnostics/simulation.py')
    files = [Path(__file__).with_name(name) for name in local] + [BASE / 'beer_game' / name for name in dependencies]
    return {str(path.relative_to(BASE)): file_hash(path) for path in files}


def config_lock(directory, spec, split_dir, data_dir):
    manifest = json.loads((split_dir / 'manifest.json').read_text())
    train_path = data_dir / BUNDLED_DEMAND[0]
    digest = file_hash(train_path)
    if digest != manifest['bundled_sources'][train_path.name]:
        raise ValueError(f'Training data checksum mismatch: {train_path}')
    invariant = {'settings': spec, 'split_sha256': file_hash(split_dir / 'manifest.json'),
                 'train_sha256': digest, 'source_sha256': code_hashes(),
                 'dependencies': {name: importlib.metadata.version(name)
                                  for name in ('tensorflow', 'numpy', 'matplotlib')},
                 'execution_env': {name: os.environ.get(name) for name in
                                   ('CUDA_VISIBLE_DEVICES', 'TF_ENABLE_ONEDNN_OPTS',
                                    'TF_NUM_INTEROP_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}}
    path = directory / 'config.json'
    invariant = json.loads(json.dumps(invariant))
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['lock'] != invariant:
            raise ValueError(f'Configuration, source, or inputs differ from {path}')
        return saved
    saved = {'lock': invariant, 'commit': source_commit(), 'python': sys.version, 'started': time.time(),
             'command': shlex.join([sys.executable, '-m', 'beer_game.experiments.local_supply_auxiliary',
                                   *sys.argv[1:]])}
    write_json(path, saved)
    return saved


def json_state(state):
    return tuple(json_state(item) for item in state) if isinstance(state, list) else state


def save_boundary(directory, game, brain, state, improved):
    previous = state.get('last')
    holder = directory / 'checkpoints'
    holder.mkdir(exist_ok=True)
    generation = Path(mkdtemp(prefix=f'{state["episode"]:05}-', dir=holder))
    name = str(generation.relative_to(directory))
    brain.saver.save(brain.session, str(generation / 'network'), write_meta_graph=False, write_state=False)
    atomic_write(generation / 'replay.npz', lambda stream: np.savez(stream, **brain.replayMemory.arrays()),
                 binary=True)
    state.update(last=name, exploration_rng=brain.rng.getstate(), sampler_rng=brain.sampler.getstate(),
                 simulator_rng=game.rng.getstate(), loss_window=brain.loss_window.tolist(),
                 valid_samples=brain.valid_samples.tolist(), normalizer_samples=brain.normalizer_samples.tolist(),
                 normalizer_fitted=brain.normalizer_fitted, epsilon=brain.epsilon, syncs=brain.syncs,
                 replay_total=brain.replayMemory.total)
    if improved:
        state['best'] = name
    write_json(directory / 'resume.json', state)
    # Older generations still retain their network checkpoint for independent validation export.
    if previous:
        (directory / previous / 'replay.npz').unlink(missing_ok=True)


def restore_boundary(directory, game, brain, state):
    path = directory / state['last']
    brain.saver.restore(brain.session, str(path / 'network'))
    with np.load(path / 'replay.npz', allow_pickle=False) as arrays:
        brain.replayMemory.restore(arrays, state['replay_total'])
    brain.timeStep = state['updates']
    brain.epsilon = state['epsilon']
    brain.syncs = state['syncs']
    brain.replaySize = len(brain.replayMemory)
    brain.loss_window[:] = state['loss_window']
    brain.valid_samples[:] = state['valid_samples']
    brain.normalizer_samples[:] = state['normalizer_samples']
    brain.normalizer_fitted = state['normalizer_fitted']
    brain.rng.setstate(json_state(state['exploration_rng']))
    brain.sampler.setstate(json_state(state['sampler_rng']))
    game.rng.setstate(json_state(state['simulator_rng']))
    game.totIterPlayed = state['interactions']
    game.curGame = state['episode']


def train(directory, spec, split_dir, data_dir, stop_after=None):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = config_lock(directory, spec, split_dir, data_dir)
        completed = directory / 'summary.json'
        if completed.is_file():
            return json.loads(completed.read_text())
        state_file = directory / 'resume.json'
        state = (json.loads(state_file.read_text()) if state_file.exists() else
                 {'episode': 0, 'seconds': 0., 'best_episode': 0, 'validation_cost': None, 'restarts': 0})
        if spec['budget'] < (stop_after or 0):
            raise ValueError('Stop cannot exceed the fixed episode budget')
        protocol = spec['protocol']
        limit = stop_after or spec['budget']
        validation = load_split(split_dir, 'validation')[:protocol['validation_paths'], :protocol['horizon']]
        training = np.load(data_dir / BUNDLED_DEMAND[0], mmap_mode='r')
        path_ids, combinations = training_schedule(len(training) - LEGACY_VALIDATION_PATHS,
                                                   spec['seed'], spec['budget'])
        schedule_hash = hashlib.sha256(np.column_stack((path_ids, combinations)).astype('<i8').tobytes()).hexdigest()
        if not (directory / 'schedule.npz').exists():
            write_npz(directory / 'schedule.npz', demand_path_id=path_ids,
                      partners=np.asarray(COMBINATIONS)[combinations])
        config = Namespace(**{**spec['simulator'], 'model_dir': str(directory)})
        game = SupplyGame(config)
        brain = game.players[WAREHOUSE].brain
        try:
            if state['episode']:
                restore_boundary(directory, game, brain, state)
                state['restarts'] += 1
            started = time.monotonic()
            prior_seconds = state['seconds']
            for episode in range(state['episode'] + 1, limit + 1):
                game.set_partners(COMBINATIONS[combinations[episode - 1]])
                game.playGame(training[path_ids[episode - 1], :protocol['horizon']], 'train')
                state.update(episode=episode, updates=brain.timeStep, interactions=game.totIterPlayed,
                             seconds=prior_seconds + time.monotonic() - started)
                budget_end = episode == spec['budget']
                if episode % protocol['diagnostics_every'] == 0 or budget_end:
                    loss = dict(zip(LOSS_FIELDS, brain.loss_window.tolist(), strict=True))
                    if not np.isfinite(list(loss.values())).all():
                        raise FloatingPointError(f'Non-finite training objective at episode {episode}')
                    write_json(directory / 'diagnostics' / f'{episode:05}.json', {**loss, 'episode': episode,
                               'interactions': game.totIterPlayed, 'updates': brain.timeStep,
                               'epsilon': brain.epsilon, 'syncs': brain.syncs, 'seconds': state['seconds']})
                    brain.loss_window.fill(0)
                improved = False
                if (episode % protocol['validate_every'] == 0 or budget_end) and brain.timeStep:
                    result = evaluate(brain, validation)
                    cost = float(result['cost'].mean())
                    write_npz(directory / 'validation' / f'{episode:05}.npz', **result,
                              checkpoint_episode=episode, updates=brain.timeStep, interactions=game.totIterPlayed)
                    improved = state['validation_cost'] is None or cost < state['validation_cost']
                    if improved:
                        state.update(best_episode=episode, validation_cost=cost)
                    print(f'{directory.name} ep={episode} updates={brain.timeStep} val={cost:.4f} '
                          f'seconds={state["seconds"]:.1f}', flush=True)
                if improved or episode % protocol['checkpoint_every'] == 0 or episode == limit:
                    save_boundary(directory, game, brain, state, improved)
                if episode % protocol['diagnostics_every'] == 0 or episode == limit:
                    write_json(directory / 'progress.json', {key: state[key] for key in
                               ('episode', 'updates', 'interactions', 'seconds', 'best_episode', 'validation_cost')})
            if state['episode'] == spec['budget']:
                if not state['best_episode']:
                    raise ValueError('Run has no trained validation checkpoint')
                summary = {key: state[key] for key in ('episode', 'updates', 'interactions', 'seconds',
                           'best_episode', 'best', 'last', 'validation_cost', 'restarts', 'syncs',
                           'valid_samples', 'normalizer_samples')}
                summary.update(**brain.parameter_counts(), schedule_sha256=schedule_hash,
                               started=saved['started'], ended=time.time())
                write_json(completed, summary)
                return summary
            return state
        except BaseException as error:
            write_json(directory / 'failure.json', {'type': type(error).__name__, 'message': str(error),
                                                    'time': time.time(), 'last_episode': state['episode']})
            raise
        finally:
            brain.train_writer.close()
            brain.session.close()
