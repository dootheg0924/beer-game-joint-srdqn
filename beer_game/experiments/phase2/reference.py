"""Scalar All-BS reference, including initialization and aggregation sensitivity."""
from collections import defaultdict

import numpy as np

from beer_game.experiments.demand import file_hash

from .cases import CASES, PRIMARY, simulator_config
from .datasets import load, prepare
from .scalar import BenchmarkGame


HU_ALL_BS = dict(zip(PRIMARY, (1.99, 4.22, 3.94, .34), strict=True))
HU_SRDQN = dict(zip(PRIMARY, (2., 4.50, 4.27, .58), strict=True))
HU_MADRL = dict(zip(PRIMARY, (2.05, 4.63, 3.39, .35), strict=True))


def all_base_stock(case_id, demand, *, cold=False):
    config = simulator_config(case_id)
    if cold:
        config.ILInit = config.AOInit = config.ASInit = [0] * 4
    game = BenchmarkGame(config)
    metrics = defaultdict(list)
    for path in demand:
        discounted = game.playGame(path, 'test')
        costs = np.array([[max(0, row[1] + row[4] - row[3]) * player.c_h
                           + max(0, row[3] - row[1] - row[4]) * player.c_p
                           for row in player.hist2] for player in game.players])
        np.testing.assert_allclose(costs.sum(axis=1), game.episode_cost, rtol=0, atol=0)
        metrics['stage_per_period'].append(costs.mean(axis=1))
        metrics['per_period'].append(costs.sum(axis=0).mean())
        metrics['episode_total'].append(costs.sum())
        metrics['excluding_first_20'].append(costs[:, 20:].sum(axis=0).mean())
        metrics['legacy_discounted_scaled'].append(sum(discounted))
    return {
        'paths': len(demand),
        **{name: np.mean(values, axis=0).tolist() for name, values in metrics.items()},
        'path_sd': float(np.std(metrics['per_period'], ddof=1)) if len(demand) > 1 else None,
    }


def reference(dataset_root, data_dir, cases=PRIMARY):
    rows = {}
    for case_id in cases:
        manifest = prepare(dataset_root, case_id, data_dir)
        demand = load(manifest, 'reference', data_dir)
        result = all_base_stock(case_id, demand)
        hu_case = CASES[case_id].demand
        result.update(
            demand_manifest_sha256=file_hash(manifest),
            hu_all_bs=HU_ALL_BS[hu_case], hu_srdqn=HU_SRDQN[hu_case], hu_madrl=HU_MADRL[hu_case],
            gap_vs_hu_all_bs=result['per_period'] - HU_ALL_BS[hu_case],
            cold=all_base_stock(case_id, demand, cold=True),
        )
        rows[case_id] = result
    return rows
