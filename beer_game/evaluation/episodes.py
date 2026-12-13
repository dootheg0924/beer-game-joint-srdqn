"""Episode-level cost and reconstruction evaluation."""
from contextlib import ExitStack
import csv

import numpy as np

from beer_game.simulator.layout import STAGES


def evaluate(game, combinations, demand, path_ids, writer, episode, reconstruction_writer=None):
    total = 0.0
    for combination in combinations:
        game.set_partners(combination)
        for path_id in path_ids:
            game.reconstruction_errors = [] if reconstruction_writer else None
            game.playGame(demand[path_id], 'test')
            if reconstruction_writer:
                errors = np.stack(game.reconstruction_errors)
                for neighbor, error in zip(game.config.modeled_neighbors, errors.transpose(1, 0, 2), strict=True):
                    reconstruction_writer.writerow((
                        episode, combination, path_id, STAGES[neighbor],
                        *np.mean(np.abs(error), axis=0), *np.mean(error ** 2, axis=0),
                    ))
                game.reconstruction_errors = None
            stage_costs = game.episode_cost / game.curTime
            cost = float(stage_costs.sum())
            writer.writerow((episode, combination, path_id, cost, *stage_costs))
            total += cost
    return total / (len(combinations) * len(path_ids))


def write_test_results(directory, game, combinations, demand, path_ids, episode):
    with ExitStack() as files:
        file = files.enter_context((directory / 'test.csv').open('w', newline=''))
        writer = csv.writer(file)
        writer.writerow(('checkpoint_episode', 'partners', 'path_id', 'cost', *STAGES))
        reconstruction_writer = None
        if game.config.warehouse_model == 'am':
            file = files.enter_context((directory / 'reconstruction.csv').open('w', newline=''))
            reconstruction_writer = csv.writer(file)
            reconstruction_writer.writerow((
                'checkpoint_episode', 'partners', 'path_id', 'neighbor',
                'mae_il', 'mae_oo', 'mae_order', 'mse_il', 'mse_oo', 'mse_order',
            ))
        return evaluate(game, combinations, demand, path_ids, writer, episode, reconstruction_writer)
