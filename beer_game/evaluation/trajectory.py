"""Capture frozen Warehouse rollouts as compressed NumPy evaluation arrays."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from beer_game.experiments.demand import load_split
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE
from beer_game.simulator.warehouse import WarehouseGame

from .summarize import load_run, validation_costs

# Per-stage arrays use the order Retailer, Warehouse, Distributor, Manufacturer.
OPENING_FIELDS = {'pre_il': 1, 'pre_oo': 2, 'arrival_order': 3, 'order': 5}


def capture(game, demand):
    trajectory = {field: [] for field in ('history', 'q_values', 'action_index', 'shipment')}
    if game.config.warehouse_model == 'am':
        trajectory.update(prediction=[], embedding=[])
    game.trajectory = trajectory
    game.period_shipments = np.empty(game.config.NoAgent)
    try:
        game.playGame(demand, 'test')
    finally:
        game.trajectory = None
        game.period_shipments = None

    rows = np.stack([player.hist2 for player in game.players], axis=1)
    final_il = np.asarray([player.IL for player in game.players])
    closing_il = np.concatenate((rows[1:, :, 1], final_il[None, :]))
    cost = (np.maximum(closing_il, 0) * game.config.c_h
            + np.maximum(-closing_il, 0) * game.config.c_p)
    np.testing.assert_allclose(game.episode_cost, cost.sum(axis=0), rtol=0, atol=1e-8)
    actions = np.asarray(trajectory['action_index'], dtype=np.int8)
    result = {
        **{key: np.asarray(values, dtype=np.float32) for key, values in trajectory.items()},
        **{key: rows[:, :, column] for key, column in OPENING_FIELDS.items()},
        'demand': demand[:game.T],
        'receipt': np.stack([player.AS[:game.T] for player in game.players], axis=1),
        'closing_il': closing_il,
        'cost': cost,
        'action_index': actions,
        'adjustment': np.asarray(game.config.actionList)[actions] * game.config.action_step,
    }
    if game.config.warehouse_model == 'am':
        result['target'] = np.stack((result['pre_il'], result['pre_oo'], result['order']),
                                    axis=-1)[:, game.config.modeled_neighbors]
    return result


def replay(directory, split, output, split_dir=None):
    saved = json.loads((directory / 'config.json').read_text())
    run = saved['run']
    summary = json.loads((directory / 'summary.json').read_text())
    config = argparse.Namespace(**saved['simulator'])
    combinations = COMBINATIONS if run['partners'] == 'mixed' else (run['partners'],)
    expected = None
    if split == 'legacy_test':
        _, expected = load_run(directory)
        demand = np.load(Path(run['data_dir']) / 'demandTs0-3.npy', mmap_mode='r')[:run['test_paths']]
    else:
        demand = load_split(split_dir, split)
    if split == 'final':
        if Path(run['split_dir']).resolve() != split_dir.resolve() or not run['validation_only']:
            raise ValueError('Final evaluation requires a run trained with this validation protocol')
        manifest = json.loads((split_dir / 'manifest.json').read_text())
        if manifest != saved['provenance']['split']:
            raise ValueError('The evaluation manifest differs from the training manifest')
        costs = validation_costs(directory, run)
        if min(costs, key=costs.get) != summary['best_episode']:
            raise ValueError(f'{directory}: checkpoint was not selected by validation')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)

    records, keys = [], []
    with TemporaryDirectory() as scratch:
        config.model_dir = scratch
        game = WarehouseGame(config)
        brain = game.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, str(directory.resolve() / 'best'))
            for combination in combinations:
                game.set_partners(combination)
                for path_id, path in enumerate(demand):
                    record = capture(game, path)
                    if expected is not None:
                        reference = expected[combination, path_id]
                        np.testing.assert_allclose(record['cost'].sum(axis=1).mean(),
                                                   float(reference['cost']), rtol=0, atol=1e-7)
                    keys.append((combination, path_id))
                    records.append(record)
        finally:
            brain.train_writer.close()
            brain.session.close()

    combinations, path_ids = zip(*keys)
    arrays = {key: np.stack([row[key] for row in records]) for key in records[0]}
    arrays.update(combination=np.asarray(combinations), path_id=np.asarray(path_ids),
                  model=run['model'], seed=run['seed'], checkpoint_episode=summary['best_episode'],
                  split=split)
    with NamedTemporaryFile(dir=output.parent) as tmp:
        np.savez_compressed(tmp, **arrays)
        tmp.flush()
        os.link(tmp.name, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('split', choices=('legacy_test', 'prediction_train', 'validation', 'final'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--split-dir', type=Path)
    args = parser.parse_args()
    if args.split != 'legacy_test' and args.split_dir is None:
        parser.error('--split-dir is required for generated demand')
    replay(args.run, args.split, args.output, args.split_dir)
