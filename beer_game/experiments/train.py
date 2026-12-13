"""Run the Warehouse experiment from the Industrial Engineering proposal."""
import argparse
from contextlib import ExitStack
import csv
import importlib.metadata
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

from beer_game.evaluation.episodes import evaluate, write_test_results
from beer_game.simulator.config import parser as beer_parser, update_config
from beer_game.simulator.layout import COMBINATIONS, NEIGHBORS, STAGES, WAREHOUSE
from beer_game.simulator.warehouse import WarehouseGame
from .demand import BUNDLED_DEMAND, LEGACY_VALIDATION_PATHS, load_split, verify_bundled_sources


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('mixed', 'oracle', 'matched', 'am'), default='mixed')
    parser.add_argument('--neighbors', choices=('both', 'retailer', 'distributor'), default='both')
    parser.add_argument('--partners', choices=('mixed', *COMBINATIONS), default='mixed')
    parser.add_argument('--seed', type=int, default=4)
    parser.add_argument('--episodes', type=int, required=True)
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=50_000)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--replay-size', type=int, default=100_000)
    parser.add_argument('--target-interval', type=int, default=10_000)
    parser.add_argument('--validate-every', type=int, default=250)
    parser.add_argument('--validation-paths', type=int, default=24)
    parser.add_argument('--test-paths', type=int, default=100)
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--diagnostics-every', type=int, default=0)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--split-dir', type=Path)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.episodes, args.horizon, args.batch_size, args.target_interval,
           args.validate_every, args.validation_paths, args.test_paths) < 1 or args.seed < 0:
        parser.error('Counts must be positive and the seed must be nonnegative')
    if args.diagnostics_every < 0 or (args.learning_rate is not None and
                                     not 0 < args.learning_rate < 1):
        parser.error('Diagnostics interval must be nonnegative and learning rate in (0, 1)')
    if not args.batch_size <= args.warmup <= args.replay_size:
        parser.error('Require batch-size <= warmup <= replay-size')
    if args.episodes * args.horizon < args.warmup:
        parser.error('The training budget must reach replay warmup')
    return args


def make_config(args):
    config = update_config(beer_parser.parse_args([
        '--gameConfig=4',
        f'--seed={args.seed}',
        f'--TLow={args.horizon}', f'--TUp={args.horizon}', f'--Ttest={args.horizon}',
        f'--maxEpisodesTrain={args.episodes}',
        f'--minReplayMem={args.warmup}', f'--maxReplayMem={args.replay_size}',
        f'--batchSize={args.batch_size}', f'--dnnUpCnt={args.target_interval}',
        '--number_cpu_active=1',
    ]))
    if getattr(args, 'learning_rate', None) is not None:
        config.lr0 = args.learning_rate
    config.warehouse_model = args.model
    config.modeled_neighbors = {
        'both': NEIGHBORS, 'retailer': (0,), 'distributor': (2,),
    }[args.neighbors]
    config.model_dir = str(args.output.resolve())
    config.saveInterval = args.episodes * args.horizon + 1
    if args.model == 'oracle':
        config.stateDim += 2 * len(NEIGHBORS)
        config.nodes[0] = config.stateDim * config.multPerdInpt
    return config


def source_commit():
    repository = Path(__file__).resolve().parents[2]
    if (repository / '.git').exists():
        return subprocess.check_output(['git', '-C', repository, 'rev-parse', 'HEAD'], text=True).strip()
    return None


def run(args):
    split_manifest = None
    if args.split_dir:
        if not args.validation_only:
            raise ValueError('Evaluate the locked final split separately from training')
        split_manifest = json.loads((args.split_dir / 'manifest.json').read_text())
        verify_bundled_sources(args.data_dir, split_manifest)
    training, testing = (np.load(args.data_dir / name, mmap_mode='r') for name in BUNDLED_DEMAND)
    if split_manifest:
        validation = load_split(args.split_dir, 'validation')
        if validation.shape != (args.validation_paths, args.horizon):
            raise ValueError('Validation split shape does not match the run configuration')
        train_count = len(training) - LEGACY_VALIDATION_PATHS
        validation_ids = range(len(validation))
    else:
        train_count = len(training) - args.validation_paths
        validation = training
        validation_ids = range(train_count, len(training))
    if train_count <= 0 or args.test_paths > len(testing):
        raise ValueError('Requested demand split exceeds bundled data')
    if args.horizon > min(training.shape[1], testing.shape[1]):
        raise ValueError('Requested horizon exceeds bundled demand paths')
    test_ids = range(args.test_paths)
    combinations = COMBINATIONS if args.partners == 'mixed' else (args.partners,)
    partner_rng = np.random.default_rng([args.seed, 0])
    demand_rng = np.random.default_rng([args.seed, 1])
    config = make_config(args)
    args.output.mkdir(parents=True)
    (args.output / 'config.json').write_text(json.dumps(
        {'run': vars(args), 'simulator': vars(config), 'provenance': {
            'commit': source_commit(),
            'command': shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
            'python': sys.version,
            'dependencies': {name: importlib.metadata.version(name)
                             for name in ('tensorflow', 'numpy', 'matplotlib', 'numpyencoder')},
            'split': split_manifest or {'training_count': train_count, 'validation_ids': list(validation_ids),
                                        'test_ids': list(test_ids)},
        }}, indent=2, default=str
    ) + '\n')
    game = WarehouseGame(config)
    brain = game.players[WAREHOUSE].brain
    columns = ('checkpoint_episode', 'partners', 'path_id', 'cost', *STAGES)
    started = time.monotonic()
    best_cost = float('inf')
    checkpoint = str(args.output.resolve() / 'best')
    best_episode = 0
    try:
        with ExitStack() as files:
            file = files.enter_context((args.output / 'validation.csv').open('w', newline=''))
            writer = csv.writer(file)
            if args.diagnostics_every:
                diagnostics_file = files.enter_context((args.output / 'diagnostics.csv').open('w', newline=''))
                diagnostics = csv.writer(diagnostics_file)
                diagnostics.writerow(('episode', 'interactions', 'updates', 'epsilon', 'mean_learning_rate',
                                      'mean_td_loss', 'mean_reconstruction_loss', 'elapsed_seconds'))
                brain.loss_window = np.zeros(4)
                if args.model == 'am':
                    reconstruction_file = files.enter_context(
                        (args.output / 'validation_reconstruction.csv').open('w', newline=''))
                    reconstruction = csv.writer(reconstruction_file)
                    reconstruction.writerow(('checkpoint_episode', 'partners', 'path_id', 'neighbor',
                                             'mae_il', 'mae_oo', 'mae_order', 'mse_il', 'mse_oo', 'mse_order'))
                else:
                    reconstruction = None
            else:
                reconstruction = None
            writer.writerow(columns)
            for episode in range(1, args.episodes + 1):
                index = (episode - 1) % train_count
                if index == 0:
                    train_order = demand_rng.permutation(train_count)
                game.set_partners(partner_rng.choice(combinations))
                game.playGame(training[train_order[index]], 'train')
                if args.diagnostics_every and (episode % args.diagnostics_every == 0 or
                                               episode == args.episodes):
                    count, td, am, lr = brain.loss_window
                    diagnostics.writerow((episode, game.totIterPlayed, brain.timeStep, brain.epsilon,
                                          lr / count if count else '', td / count if count else '',
                                          am / count if count and args.model == 'am' else '',
                                          time.monotonic() - started))
                    brain.loss_window.fill(0)
                    diagnostics_file.flush()
                should_validate = episode % args.validate_every == 0 or episode == args.episodes
                if should_validate and brain.timeStep:
                    cost = evaluate(game, combinations, validation, validation_ids, writer, episode, reconstruction)
                    if reconstruction:
                        reconstruction_file.flush()
                    file.flush()
                    print(f'{episode=} updates={brain.timeStep} val_cost={cost:.4f} '
                          f'seconds={time.monotonic() - started:.1f}', flush=True)
                    if cost < best_cost:
                        best_cost, best_episode = cost, episode
                        brain.saver.save(brain.session, checkpoint)
        if args.diagnostics_every:
            brain.saver.save(brain.session, str(args.output.resolve() / 'last'), write_state=False)
        if not args.validation_only:
            brain.saver.restore(brain.session, checkpoint)
            test_cost = write_test_results(args.output, game, combinations, testing, test_ids, best_episode)
            print(f'{best_episode=} test_cost={test_cost:.4f}', flush=True)
        (args.output / 'summary.json').write_text(json.dumps({
            'best_episode': best_episode,
            'validation_cost': best_cost,
            'updates': brain.timeStep,
            'interactions': game.totIterPlayed,
            'last_episode': args.episodes,
            'seconds': time.monotonic() - started,
        }, indent=2) + '\n')
    finally:
        brain.train_writer.close()
        brain.session.close()


if __name__ == '__main__':
    run(parse_args())
