"""Check both 101-period metrics against the pinned upstream scalar evaluator."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np

from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.phase2.cases import PRIMARY, simulator_config
from scripts.verify_phase2_upstream import UPSTREAM, upstream_simulator

from .data import inputs
from .metrics import evaluate


def verify(root, data_dir):
    original = upstream_simulator()
    rows = {}
    for case in PRIMARY:
        _, validation, _ = inputs(case, root / 'datasets', data_dir)
        paths = validation[:3]
        config = simulator_config(case)
        result = evaluate(config, paths, conditions=('BBB',))
        legacy = []
        raw = []
        for horizon in (100, 101):
            fixed = deepcopy(config)
            fixed.Ttest = horizon - 1  # Public playGame runs while curTime <= T.
            game = original(fixed)
            assert game.config.gamma == .99
            evaluations = [sum(game.playGame(path, 'test')) for path in paths]
            if game.curTime != horizon:
                raise AssertionError(f'Expected {horizon} actual periods')
            error = float(np.max(np.abs(result[f'legacy_{horizon}'] - evaluations)))
            np.testing.assert_allclose(error, 0, rtol=0, atol=1e-12)
            legacy.append(error)
            if horizon == 100:
                for path in paths:
                    game.playGame(path, 'test')
                    raw.append(sum(-step[6] * 200 for p in game.players for step in p.hist2) / 100)
        np.testing.assert_allclose(result['physical_100'], raw, rtol=0, atol=1e-12)
        rows[case] = {'paths': len(paths), 'legacy_100_max_abs_error': legacy[0],
                      'legacy_101_max_abs_error': legacy[1],
                      'physical_100_max_abs_error': float(np.max(np.abs(result['physical_100'] - raw)))}
    return {'upstream_commit': UPSTREAM, 'cases': rows}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/phase25'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/phase25/upstream_metrics.json'))
    args = parser.parse_args()
    write_json(args.output, verify(args.root, args.data_dir))
