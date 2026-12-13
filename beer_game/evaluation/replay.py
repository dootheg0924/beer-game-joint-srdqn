"""Verify a held-out test run from its checkpoint and recover Warehouse backlog."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

from beer_game.simulator.layout import NEIGHBORS, WAREHOUSE
from beer_game.simulator.warehouse import WarehouseGame


def replay(directory):
    saved = json.loads((directory / 'config.json').read_text())
    config = argparse.Namespace(**saved['simulator'])
    demand = np.load(Path(saved['run']['data_dir']) / 'demandTs0-3.npy', mmap_mode='r')
    with (directory / 'test.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))

    with TemporaryDirectory() as scratch:
        config.model_dir = scratch
        if not hasattr(config, 'modeled_neighbors'):
            config.modeled_neighbors = NEIGHBORS
        game = WarehouseGame(config)
        player = game.players[WAREHOUSE]
        brain = player.brain
        try:
            brain.saver.restore(brain.session, str(directory.resolve() / 'best'))
            backlog_rows = []
            for row in rows:
                game.set_partners(row['partners'])
                game.playGame(demand[int(row['path_id'])], 'test')
                cost = game.episode_cost.sum() / game.curTime
                if not np.isclose(cost, float(row['cost']), rtol=0, atol=1e-7):
                    raise ValueError(f'Test cost changed after checkpoint restore in {directory}: {row}')
                # Each row records opening inventory. The next opening inventory equals
                # this period's closing inventory, and the last period uses the final IL.
                closing_inventory = [record[1] for record in player.hist[1:]] + [player.IL]
                backlog = np.maximum(-np.asarray(closing_inventory), 0).mean()
                backlog_rows.append((row['partners'], row['path_id'], backlog))
        finally:
            brain.train_writer.close()
            brain.session.close()

    with NamedTemporaryFile(mode='w', newline='', dir=directory, delete=False) as file:
        writer = csv.writer(file)
        writer.writerow(('partners', 'path_id', 'mean_warehouse_backlog'))
        writer.writerows(backlog_rows)
    Path(file.name).replace(directory / 'backlog.csv')
    print(f'{directory}: verified {len(rows)} test episodes and recorded Warehouse backlog')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    for run in parser.parse_args().runs:
        replay(run)
