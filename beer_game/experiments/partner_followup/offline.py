"""Score four action rules with held-out costs under the factual partner label."""
import numpy as np

from beer_game.experiments.partner_diagnostics.data import labels, write_npz
from beer_game.experiments.partner_diagnostics.decision import TARGETS

from .shared import TIMES, file_records, load, lock_run

METHODS = ('mixed', 'blind', 'posterior', 'reference')


def choose_and_score(cost, orders, observed_order, probability_b, label_b):
    """Selection uses the first half of paired draws. Scores use only the second half."""
    if cost.shape[-1] < 4 or cost.shape[-1] % 2:
        raise ValueError('Two equal draw sets are required')
    quantities, indices = np.unique(orders, return_index=True)
    if not np.array_equal(cost, cost[:, indices[np.searchsorted(quantities, orders)]]):
        raise ValueError('Clipped action aliases have different costs')
    cost = cost[:, indices]
    half = cost.shape[-1] // 2
    mean = cost[..., :half].mean(axis=-1)
    factual = int(not label_b)
    blind = mean.mean(axis=0).argmin()
    posterior = (probability_b * mean[0] + (1 - probability_b) * mean[1]).argmin()
    hard = mean[int(probability_b < .5)].argmin()
    reference = mean[factual].argmin()
    mixed, = np.flatnonzero(quantities == observed_order)
    choices = (mixed, blind, posterior, reference)
    holdout = cost[factual, :, half:]
    return quantities[list(choices)], holdout[list(choices)], quantities[hard], holdout[hard]


def run_offline(prior, output):
    rollout = load(prior / 'rollouts/mixed.npz')
    prediction_files = {target: prior / 'identify' / f'mixed-{target}-10.npz' for target in TARGETS}
    inputs = [prior / 'rollouts/mixed.npz', *prediction_files.values(),
              *[prior / 'snapshots' / f'mixed-{t:04}.npz' for t in TIMES],
              *sorted((prior / 'decision').glob('mixed-*.npz'))]
    lock_run(output / 'manifest.json', {'prior': str(prior), 'inputs_sha256': file_records(inputs, prior),
                                       'classifier': 'forest', 'history': 10, 'continuation': 'mixed'})
    test_index = {int(i): row for row, i in enumerate(rollout['episode_id'])}
    results = {}
    for target, stage in TARGETS.items():
        probe = load(prediction_files[target])
        selected, = np.flatnonzero(probe['model'] == 'forest')
        prob_by_snapshot = dict(zip(probe['snapshot_id'].ravel(),
                                    probe['probability_b'][selected].round(10).ravel(), strict=True))
        records = []
        for t in TIMES:
            snapshots = load(prior / 'snapshots' / f'mixed-{t:04}.npz')
            label = labels(snapshots['partner_combination'], target)
            # Validate the policy metadata against the actual physical opening snapshot.
            np.testing.assert_array_equal(label, ~snapshots['sterman'][:, stage])
            for start in range(0, len(label), 8):
                shard = load(prior / 'decision' / f'mixed-{t:04}-{start:04}.npz')
                partner, = np.flatnonzero(shard['target'] == target)
                continuation, = np.flatnonzero(shard['continuation'] == 'mixed')
                costs = shard['cost'][:, partner, continuation].sum(axis=-1, dtype=np.float64)
                for j, sid in enumerate(shard['snapshot_id']):
                    idx = start + j
                    assert sid == snapshots['snapshot_id'][idx]
                    ep = int(snapshots['episode_id'][idx])
                    path = int(snapshots['demand_path_id'][idx])
                    p_b = prob_by_snapshot[sid]
                    i = test_index[ep]
                    assert rollout['split'][i] == 'test' and rollout[f'{target}_label_b'][i] == label[idx]
                    np.testing.assert_array_equal(snapshots['history'][idx, -1], rollout['observations'][i, t])
                    quantities, holdout, hard_order, hard_cost = choose_and_score(
                        costs[j], shard['candidate_order'][j], rollout['warehouse_orders'][i, t], p_b, label[idx])
                    records.append((sid, ep, path, t, snapshots['partner_combination'][idx], label[idx],
                                    p_b, quantities, holdout, hard_order, hard_cost))
        names = ('snapshot_id', 'episode_id', 'demand_path_id', 'time_step', 'partner_combination', 'label_b',
                 'probability_b', 'order', 'heldout_cost', 'hard_order', 'hard_cost')
        results[target] = {name: np.asarray(values) for name, values in zip(names, zip(*records), strict=True)}
        write_npz(output / f'{target}.npz', method=np.array(METHODS), **results[target])
    # If the target partner remains factual, the two tables encode one physical branch.
    np.testing.assert_array_equal(results['retailer']['snapshot_id'], results['distributor']['snapshot_id'])
    for method in (0, 3):
        np.testing.assert_array_equal(results['retailer']['order'][:, method],
                                      results['distributor']['order'][:, method])
        np.testing.assert_array_equal(results['retailer']['heldout_cost'][:, method],
                                      results['distributor']['heldout_cost'][:, method])
