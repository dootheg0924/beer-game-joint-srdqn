"""Experiment A rollout and paired Monte Carlo estimators."""
import numpy as np
from scipy.stats import t as student_t

from beer_game.simulator.layout import WAREHOUSE
from .data import derived_seed
from .simulation import MIXED, Simulation, Snapshot

TARGETS = {'retailer': 0, 'distributor': 2}
POLICIES = ('B', 'S')
OPERATIONS = ('warehouse_holding_units', 'warehouse_backlog_units',
              'warehouse_order_units', 'warehouse_receipt_units')


def branch_costs(rules, snapshots, continuations, mixed_action, seed, reps):
    """Axes are snapshot, target, continuation, B/S, adjustment, replicate, stage/metric."""
    n = len(snapshots['snapshot_id'])
    t = int(snapshots['time_step'][0])
    horizon = rules.config.Ttest
    actions = rules.adjustments
    dims = n, len(TARGETS), len(continuations), 2, len(actions), reps, 4
    costs = np.empty(dims, dtype=np.float32)
    operations = np.empty_like(costs)
    future_seeds = np.array([
        [derived_seed(seed, 1, int(path), t, r) for r in range(reps)]
        for path in snapshots['demand_path_id']
    ], dtype=np.uint64)
    future = np.empty((horizon, n, reps), dtype=np.uint8)
    # Only the current and future demand rows can be consumed after snapshot restore.
    future[:t] = 0
    future[t] = snapshots['current_demand'][:, None]
    for sample in range(n):
        for r, future_seed in enumerate(future_seeds[sample]):
            future[t + 1:, sample, r] = np.random.default_rng(future_seed).integers(
                0, 3, size=horizon - t - 1, dtype=np.uint8)
    event_seeds = np.array([
        [derived_seed(seed, 2, int(path), t, r) for r in range(reps)]
        for path in snapshots['demand_path_id']
    ], dtype=np.uint64)
    sample_i, policy_i, action_i, replicate_i = np.indices((n, 2, len(actions), reps)).reshape(4, -1)
    events = rules.lead_events(horizon, event_seeds[sample_i, replicate_i])
    demand = future[:, sample_i, replicate_i]

    for j, stage in enumerate(TARGETS.values()):
        sterman = snapshots['sterman'][sample_i].copy()
        sterman[:, stage] = policy_i == 1
        state = Snapshot(t, snapshots['il'][:, sample_i], snapshots['oo'][:, sample_i],
                         snapshots['ao'][:, :, sample_i], snapshots['shipments'][:, :, sample_i],
                         snapshots['history'][sample_i], sterman)
        for k, continuation in enumerate(continuations):
            sim = Simulation(rules, demand, events, state)
            total = np.zeros_like(sim.il)
            ops = np.zeros_like(sim.il)
            for period in range(t, horizon):
                row = sim.step(mixed_action if continuation == MIXED else None,
                               forced_adjustment=actions[action_i] if period == t else None)
                total += row.cost
                ops[0] += np.maximum(0, sim.il[WAREHOUSE])
                ops[1] += np.maximum(0, -sim.il[WAREHOUSE])
                ops[2] += row.order[WAREHOUSE]
                ops[3] += row.receipt[WAREHOUSE]
            shape = n, 2, len(actions), reps, 4
            costs[:, j, k] = total.T.reshape(shape)
            operations[:, j, k] = (ops.T / (horizon - t)).reshape(shape)
    return {
        'cost': costs, 'operation_mean': operations, 'future_demand_seed': future_seeds,
        'future_lead_seed': event_seeds, 'replicate_id': np.arange(reps),
        'snapshot_id': snapshots['snapshot_id'], 'adjustment': actions,
        'candidate_order': np.maximum(0, snapshots['history'][:, -1, -1, None] + actions),
        'target': np.array(list(TARGETS)), 'continuation': np.array(continuations),
        'partner_policy': np.array(POLICIES), 'operation': np.array(OPERATIONS),
    }


def selection_metrics(cost, orders, budget=None):
    """One snapshot/target/continuation, with paired reps on the last axis."""
    if budget is None:
        budget = cost.shape[-1] // 2
    _, unique = np.unique(orders, return_index=True)
    cost = cost[:, unique]
    q = cost.mean(axis=-1)
    tied = np.isclose(q, q.min(axis=1, keepdims=True), rtol=0, atol=1e-9)
    point_disagreement = not np.any(tied[0] & tied[1])
    plugin = q.mean(axis=0).min() - q.min(axis=1).mean()

    half = cost.shape[-1] // 2
    selection = cost[:, :, :budget].mean(axis=-1)
    winners = selection.argmin(axis=1)
    blind = selection.mean(axis=0).argmin()
    evaluation = cost[:, :, half:half + budget]
    contrast = (evaluation[:, blind] - evaluation[np.arange(2), winners]).mean(axis=0)

    # Simultaneous one-sided bounds over all competitors of the two selected winners.
    confidence = False
    if winners[0] != winners[1]:
        gap = evaluation - evaluation[np.arange(2), winners, None, :]
        mask = np.arange(len(unique)) != winners[:, None]
        diffs = gap[mask]
        critical = student_t.ppf(1 - .05 / len(diffs), df=budget - 1)
        confidence = bool(np.all(diffs.mean(axis=1) > critical * diffs.std(axis=1, ddof=1) / np.sqrt(budget)))
    return {
        'preferred_b': orders[unique[np.flatnonzero(tied[0])[0]]],
        'preferred_s': orders[unique[np.flatnonzero(tied[1])[0]]],
        'minimizers_b': '|'.join(str(int(q)) for q in orders[unique[tied[0]]]),
        'minimizers_s': '|'.join(str(int(q)) for q in orders[unique[tied[1]]]),
        'n_distinct_orders': len(unique), 'n_minimizers_b': tied[0].sum(), 'n_minimizers_s': tied[1].sum(),
        'point_disagreement': int(point_disagreement), 'confirmed_disagreement': int(confidence),
        'plugin_value': max(0., plugin), 'heldout_value': contrast.mean(),
        'heldout_mc_se': contrast.std(ddof=1) / np.sqrt(budget),
        'selected_b': orders[unique[winners[0]]], 'selected_s': orders[unique[winners[1]]],
        'selected_blind': orders[unique[blind]],
        'mean_cost_b_minus_s': (q[0] - q[1]).mean(),
        'mean_abs_centered_difference': np.abs((q[0] - q[0].mean()) - (q[1] - q[1].mean())).mean(),
    }
