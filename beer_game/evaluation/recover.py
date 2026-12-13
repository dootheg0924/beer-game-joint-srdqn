"""Finish a test interrupted after all Warehouse training and validation completed."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

from beer_game.models.srdqn import tf
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE
from beer_game.simulator.warehouse import WarehouseGame

from .episodes import write_test_results
from .summarize import load_run, validation_costs


def verify_partial_test(source, completed):
    with (completed / 'test.csv').open(newline='') as file:
        complete_rows = list(csv.DictReader(file))
    lines = (source / 'test.csv').read_text().splitlines(keepends=True)
    # The CSV contains one numeric record per line. A buffered write can end mid-line.
    if lines and not lines[-1].endswith('\n'):
        lines.pop()
    partial_rows = list(csv.DictReader(lines))
    if partial_rows != complete_rows[:len(partial_rows)]:
        raise ValueError(f'Saved test rows differ from the restored checkpoint in {source}')
    return len(partial_rows)


def finish(source, output):
    if output.exists():
        raise FileExistsError(output)
    saved = json.loads((source / 'config.json').read_text())
    run = saved['run']
    if run['validation_only'] or (source / 'summary.json').exists() or not (source / 'test.csv').is_file():
        raise ValueError(f'Expected an interrupted final test in {source}')
    costs = validation_costs(source, run)
    best_episode = min(costs, key=costs.get)
    checkpoint = str(source.resolve() / 'best')

    def updates(episode):
        return episode * run['horizon'] - run['warmup'] + 1

    if int(tf.train.load_variable(checkpoint, 'Variable')) != updates(best_episode):
        raise ValueError(f'Checkpoint update count does not match validation selection in {source}')

    combinations = COMBINATIONS if run['partners'] == 'mixed' else (run['partners'],)
    demand = np.load(Path(run['data_dir']) / 'demandTs0-3.npy', mmap_mode='r')
    started = time.monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.finishing-test-') as temp:
        staging = Path(temp) / output.name
        staging.mkdir()
        config = argparse.Namespace(**saved['simulator'])
        config.model_dir = str(staging.resolve())
        game = WarehouseGame(config)
        brain = game.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, checkpoint)
            test_cost = write_test_results(
                staging, game, combinations, demand, range(run['test_paths']), best_episode
            )
        finally:
            brain.train_writer.close()
            brain.session.close()

        verified_rows = verify_partial_test(source, staging)
        for checkpoint_file in source.glob('best.*'):
            shutil.copy2(checkpoint_file, staging)
        tf.train.update_checkpoint_state(str(staging), 'best')
        shutil.copy2(source / 'validation.csv', staging)
        run['output'] = str(output)
        saved['simulator']['model_dir'] = str(output.resolve())
        (staging / 'config.json').write_text(json.dumps(saved, indent=2) + '\n')
        (staging / 'summary.json').write_text(json.dumps({
            'best_episode': best_episode,
            'validation_cost': costs[best_episode],
            'updates': updates(run['episodes']),
            'recovered_from': str(source),
            'verified_partial_test_rows': verified_rows,
            'reevaluation_seconds': time.monotonic() - started,
        }, indent=2) + '\n')
        load_run(staging)
        staging.rename(output)
    print(f'{output}: {best_episode=} {verified_rows=} {test_cost=:.4f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    finish(args.source, args.output)
