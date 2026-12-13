"""Cross-check diagnostic artifacts against the scalar simulator and a separate run."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from beer_game.evaluation.trajectory import capture
from beer_game.experiments.demand import file_hash
from beer_game.simulator.game import clBeerGame
from beer_game.simulator.layout import POLICY, WAREHOUSE
from beer_game.simulator.warehouse import WarehouseGame
from .data import write_json
from .decision import TARGETS
from .report import SCORE_DECIMALS, load
from .simulation import MIXED


class ScalarCounterfactual(WarehouseGame):
    def getAction(self, stage):
        if stage == WAREHOUSE and self.curTime == self.intervention_time:
            self.players[stage].action = np.eye(self.config.actionListLen)[self.intervention_index]
        else:
            super().getAction(stage)

    def branch(self, snapshot, demand, stage, policy, continuation, action):
        t = int(snapshot['time_step'][0])
        self.intervention_time, self.intervention_index = t, action
        self.set_partners(snapshot['partner_combination'][0])
        partner = self.players[stage]
        partner.compTypeTest = POLICY[policy]
        warehouse = self.players[WAREHOUSE]
        warehouse.compTypeTest = 'srdqn'
        self.resetGame(demand, 'test')
        self.curTime = t
        for i, player in enumerate(self.players):
            player.IL = snapshot['il'][i, 0]
            player.OO = snapshot['oo'][i, 0]
            player.AO.fill(0)
            player.AS.fill(0)
            stop = t + len(snapshot['ao'])
            player.AO[t:stop] = snapshot['ao'][:, i, 0]
            player.AS[t:stop] = snapshot['shipments'][:, i, 0]
        warehouse.AS[t - 1] = snapshot['history'][0, -1, 3]
        np.testing.assert_array_equal(warehouse.getCurState(t), snapshot['history'][0, -1])
        warehouse.brain.currentState = snapshot['history'][0].copy()
        stats = np.zeros(4)
        for period in range(t, self.T):
            self.handelAction()
            warehouse.compTypeTest = 'srdqn' if continuation == MIXED else 'bs'
            self.next()
            if continuation == MIXED:
                warehouse.brain.train(warehouse.nextObservation, warehouse.action, warehouse.curReward,
                                      self.curTime == self.T, 'test')
            stats += [max(warehouse.IL, 0), max(-warehouse.IL, 0),
                      warehouse.hist2[-1][5], warehouse.AS[period]]
        return self.episode_cost.copy(), (stats / (self.T - t)).astype(np.float32)


def verify_scalar(raw, settings):
    checkpoint = settings['inspection_checkpoint']
    if checkpoint is None:
        raise ValueError('Scalar checkpoint cross-check requires the original Mixed SRDQN checkpoint')
    directory = Path(checkpoint['directory'])
    for name, digest in checkpoint['files_sha256'].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f'Checkpoint file changed: {directory / name}')
    saved = json.loads((directory / 'config.json').read_text())['simulator']
    demand = load(raw / 'paths.npz')['demand']
    horizon = settings['horizon']
    behavior_counts = {}
    branch_count = 0
    with TemporaryDirectory() as scratch:
        config = Namespace(**{**saved, 'model_dir': scratch, 'Ttest': horizon})
        scalar = ScalarCounterfactual(config)
        scalar.intervention_time = -1
        brain = scalar.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, str(directory.resolve() / 'best'))
            for behavior in settings['behaviors']:
                scalar.intervention_time = -1
                data = load(raw / 'rollouts' / f'{behavior}.npz')
                test_ids = np.unique(data['demand_path_id'][data['split'] == 'test'])[:4]
                episodes = np.flatnonzero(np.isin(data['demand_path_id'], test_ids))
                for i in episodes:
                    combo = data['partner_combination'][i]
                    path = demand[data['demand_path_id'][i]]
                    scalar.players[WAREHOUSE].compTypeTest = 'srdqn'
                    if behavior == MIXED:
                        scalar.set_partners(combo)
                        record = capture(scalar, path)
                        np.testing.assert_array_equal(record['history'][:, -1], data['observations'][i])
                        np.testing.assert_array_equal(record['order'][:, WAREHOUSE], data['warehouse_orders'][i])
                    else:
                        fixed_config = Namespace(**{**saved, 'Ttest': horizon, 'agentTypes': ['bs'] * 4})
                        game = clBeerGame(fixed_config)
                        for stage, label in zip((0, 2, 3), combo, strict=True):
                            game.players[stage].compTypeTest = POLICY[label]
                        game.playGame(path, 'test')
                        player = game.players[WAREHOUSE]
                        record = np.array(player.hist2)
                        features = np.column_stack((np.maximum(0, -record[:, 1]), np.maximum(0, record[:, 1]),
                                                    record[:, 2], np.r_[0, player.AS[:horizon - 1]], record[:, 3]))
                        np.testing.assert_array_equal(features, data['observations'][i])
                        np.testing.assert_array_equal(record[:, 5], data['warehouse_orders'][i])
                behavior_counts[behavior] = len(episodes)
                for t in settings['snapshot_times']:
                    snapshots = load(raw / 'snapshots' / f'{behavior}-{t:04}.npz')
                    result = load(raw / 'decision' / f'{behavior}-{t:04}-0000.npz')
                    snapshot = {key: value[..., :1] if key in ('il', 'oo', 'ao', 'shipments') else value[:1]
                                for key, value in snapshots.items() if value.ndim}
                    for replicate in (0, settings['replications'] - 1):
                        rng = np.random.default_rng(result['future_demand_seed'][0, replicate])
                        path = np.zeros(horizon, dtype=np.uint8)
                        path[t] = snapshot['current_demand'][0]
                        path[t + 1:] = rng.integers(0, 3, size=horizon - t - 1, dtype=np.uint8)
                        for j, k, p, a in np.ndindex(tuple(result['cost'].shape[1:5])):
                            target = str(result['target'][j])
                            cost, operations = scalar.branch(snapshot, path, TARGETS[target],
                                                             result['partner_policy'][p],
                                                             result['continuation'][k], a)
                            index = 0, j, k, p, a, replicate
                            np.testing.assert_array_equal(cost, result['cost'][index])
                            np.testing.assert_array_equal(operations, result['operation_mean'][index])
                            branch_count += 1
        finally:
            brain.train_writer.close()
            brain.session.close()
    return {'scalar_episodes': behavior_counts, 'scalar_branch_comparisons': branch_count,
            'checkpoint_hashes_verified': True}


def compare_runs(raw, replay, shorter=False):
    files = sorted(path.relative_to(raw) for path in raw.rglob('*.npz'))
    if files != sorted(path.relative_to(replay) for path in replay.rglob('*.npz')):
        raise ValueError('Raw file sets differ')
    exact, float_comparisons, maximum = 0, 0, 0.
    replication_axis = {'cost': -2, 'operation_mean': -2, 'future_demand_seed': -1,
                        'future_lead_seed': -1, 'replicate_id': -1}
    for file in files:
        with np.load(raw / file, allow_pickle=False) as first, np.load(replay / file, allow_pickle=False) as second:
            if sorted(first.files) != sorted(second.files):
                raise ValueError(f'Array names differ: {file}')
            for key in first.files:
                ref, other = first[key], second[key]
                note = f'{file} / {key}'
                if shorter and file.parts[0] == 'decision' and key in replication_axis:
                    axis = replication_axis[key]
                    if other.shape[axis] >= ref.shape[axis]:
                        raise ValueError(f'Expected a smaller replication budget: {note}')
                    ref = np.take(ref, np.arange(other.shape[axis]), axis=axis)
                if file.parts[0] == 'identify' and key in ('probability_b', 'validation_log_loss'):
                    np.testing.assert_allclose(ref, other, rtol=0, atol=1e-12, err_msg=note)
                    np.testing.assert_array_equal(ref.round(SCORE_DECIMALS), other.round(SCORE_DECIMALS),
                                                  err_msg=note)
                    maximum = max(maximum, float(np.max(np.abs(ref - other))))
                    float_comparisons += 1
                else:
                    np.testing.assert_array_equal(ref, other, err_msg=note)
                    exact += 1
    return {'raw_archives_compared': len(files), 'exact_arrays': exact,
            'classifier_float_arrays_compared': float_comparisons,
            'largest_classifier_float_difference': maximum}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--shorter', type=Path, help='run with fewer draws for exact prefix comparison')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    settings = json.loads((args.raw / 'manifest.json').read_text())['settings']
    result = verify_scalar(args.raw, settings)
    if args.replay:
        result['same_budget_replay'] = compare_runs(args.raw, args.replay)
    if args.shorter:
        result['shorter_budget_prefix'] = compare_runs(args.raw, args.shorter, shorter=True)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
