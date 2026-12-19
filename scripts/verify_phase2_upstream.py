"""Compare Phase 2 logistics to the pinned public SRDQN simulator."""
import argparse
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import matplotlib
import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.phase2.cases import PRIMARY, simulator_config
from beer_game.experiments.phase2.datasets import load, prepare
from beer_game.experiments.phase2.reference import HU_ALL_BS
from beer_game.experiments.phase2.scalar import BenchmarkGame


UPSTREAM = 'ca2bb90a5ee3a45fa89cfadf56354369a62bf5a8'


def upstream_simulator():
    # Scripted policies never construct the original TensorFlow 1 learner.
    learner = ModuleType('SRDQN')
    learner.DQN = None
    agents = ModuleType('BGAgent')
    simulator = ModuleType('clBeergame')
    with patch.dict(sys.modules, {'SRDQN': learner, 'BGAgent': agents, 'clBeergame': simulator}):
        with matplotlib.rc_context():
            for name, module in [('BGAgent', agents), ('plotting', ModuleType('plotting')),
                                 ('clBeergame', simulator)]:
                source = subprocess.check_output(['git', 'show', f'{UPSTREAM}:{name}.py'])
                exec(compile(source, f'{UPSTREAM}:{name}.py', 'exec'), vars(module))
                sys.modules[name] = module
    return simulator.clBeerGame


def start(game, path, forced):
    if forced:
        game.config.ifPlaySavedData = True
        game.loaded_dqn_actions = np.resize(np.arange(game.config.actionListLen), len(path))
        for agent in game.players:
            agent.compTypeTest = 'srdqn'
    game.resetGame(path, 'test')


def compare(dataset_root, data_dir):
    upstream = upstream_simulator()
    result = {}
    for case in PRIMARY:
        manifest = prepare(dataset_root, case, data_dir)
        path = load(manifest, 'reference', data_dir)[0]
        config = simulator_config(case)
        original = deepcopy(config)
        # The official CLI uses Manufacturer 1+2, which has the same runtime sum.
        if case != 'basic':
            original.leadRecOrderUp_aux[3] = 1
            original.leadRecItemUp_aux[3] = 2
        outcome = {}
        for forced in (False, True):
            local, public = BenchmarkGame(config), upstream(original)
            start(local, path, forced)
            start(public, path, forced)
            cost_error = 0.
            for t in range(len(path)):
                np.testing.assert_array_equal(local.players[1].getCurState(t),
                                              public.players[1].getCurState(t))
                prior_cost = local.episode_cost.copy()
                for game in (local, public):
                    game.handelAction()
                    game.next()
                for player, other in zip(local.players, public.players, strict=True):
                    np.testing.assert_array_equal([player.IL, player.OO, *player.hist2[-1][3:6]],
                                                  [other.IL, other.OO, *other.hist2[-1][3:6]])
                    np.testing.assert_array_equal(player.AS, other.AS)
                    np.testing.assert_array_equal(player.AO, other.AO)
                public_cost = np.array([-200 * player.curReward for player in public.players])
                cost_error = max(cost_error, float(np.max(np.abs(local.episode_cost - prior_cost - public_cost))))
            np.testing.assert_allclose(cost_error, 0, rtol=0, atol=1e-12)
            outcome['fixed_action' if forced else 'all_bs'] = {
                'periods': len(path), 'cost_max_abs_error': cost_error,
                'episode_total': float(local.episode_cost.sum()),
            }
        result[case] = outcome
    return {'upstream_commit': UPSTREAM, 'cases': result,
            'official_bundled_cost_conventions': compare_aggregation(upstream, data_dir)}


def compare_aggregation(upstream, data_dir):
    filenames = {
        'basic': 'demandTs0-3.npy', 'normal': 'demandTs1-10-2.npy',
        'uniform': 'demandTs0-9.npy', 'classic': 'demandTs2.npy',
    }
    result = {}
    for case, filename in filenames.items():
        source = data_dir / filename
        paths = np.load(source, mmap_mode='r', allow_pickle=False)[:1 if case == 'classic' else 100]
        config = simulator_config(case)
        current, public = BenchmarkGame(config), upstream(deepcopy(config))
        physical, discounted_100, discounted_101 = [], [], []
        for path in paths:
            discounted_100.append(sum(current.playGame(path, 'test')))
            physical.append(float(current.episode_cost.sum()) / current.T)
            discounted_101.append(sum(public.playGame(path, 'test')))
            assert public.curTime == current.curTime + 1
        result[case] = {
            'file': filename, 'sha256': file_hash(source), 'paths': len(paths),
            'period_cost_sum_stages': float(np.mean(physical)),
            'period_cost_mean_stages': float(np.mean(physical)) / 4,
            'legacy_discounted_scaled_100': float(np.mean(discounted_100)),
            'official_discounted_scaled_101': float(np.mean(discounted_101)),
            'hu_all_bs': HU_ALL_BS[case],
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', type=Path, default=Path('logs/phase2/datasets'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/phase2/upstream_parity.json'))
    args = parser.parse_args()
    write_json(args.output, compare(args.datasets, args.data_dir))
