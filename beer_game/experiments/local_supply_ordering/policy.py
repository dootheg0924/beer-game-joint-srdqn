"""Collect common decision states and replay factual Monte Carlo branches."""
from dataclasses import fields
import json
from pathlib import Path
import time

import numpy as np

from beer_game.experiments.demand import file_hash, load_split
from beer_game.experiments.local_supply_auxiliary.replay import WINDOWS
from beer_game.experiments.partner_diagnostics.data import derived_seed, write_npz
from beer_game.experiments.partner_diagnostics.simulation import Rules, Simulation, Snapshot, sterman_flags
from beer_game.experiments.supply_when_where.common import read_npz
from beer_game.experiments.supply_when_where.inputs import frozen
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .inputs import B_PATHS, C_PATHS, COLLECTORS, DRAWS, HORIZON, MC_SEED, METHODS, SENS_PATHS, TIMES
from .inputs import read_demand, records_for

STATE_FIELDS = tuple(field.name for field in fields(Snapshot) if field.name != 'time')
STAGE_FIRST = ('il', 'oo', 'ao', 'shipments')
WIDTH = 8  # Snapshot lanes per rollout batch, before expanding orders and draws.


def collect(brain, demand, times):
    rules = Rules(brain.config)
    path_id = np.tile(np.arange(len(demand)), len(COMBINATIONS))
    partners = np.repeat(COMBINATIONS, len(demand))
    case_demand = demand[path_id].T
    event_seeds = np.full(len(path_id), brain.config.seed)
    sim = Simulation.start(rules, case_demand, rules.lead_events(len(case_demand), event_seeds),
                           sterman_flags(partners))
    results = []
    receipt = []
    while sim.time <= times[-1]:
        t = sim.time
        if t in times:
            state = sim.snapshot(sim.lanes)
            row = {key: (np.moveaxis(getattr(state, key), -1, 0) if key in STAGE_FIRST
                         else getattr(state, key)) for key in STATE_FIELDS}
            row.update(time=np.full(len(path_id), t), path_id=path_id, partner=partners,
                       collector=np.repeat(brain.method, len(path_id)), current_demand=case_demand[t],
                       recent_receipts=np.stack(receipt[-4:], axis=1))
            np.testing.assert_array_equal(row['history'][:, -1, 3], row['recent_receipts'][:, -1])
            np.testing.assert_array_equal(row['history'][:, -1, 4], row['ao'][:, 0, WAREHOUSE])
            results.append(row)
        receipt.append(sim.step(lambda hist: brain.action_scores(hist).argmax(axis=1)).receipt[WAREHOUSE].copy())
    return results


def draw_bank(path_id, time_step, reps):
    """The path/time pair, stream, half and draw identify each random seed."""
    if reps < 4 or reps % 2:
        raise ValueError('Monte Carlo draws must have two equal halves')
    coordinates = [(half, index) for half in range(2) for index in range(reps // 2)]
    demand_seed, lead_seed = [
        np.array([[derived_seed(MC_SEED, stream, int(p), time_step, half, i) for half, i in coordinates]
                  for p in path_id], dtype=np.uint64)
        for stream in range(2)
    ]
    future = np.array([
        np.random.default_rng(seed).integers(0, 3, size=HORIZON - 1, dtype=np.uint8)
        for seed in demand_seed.ravel()
    ]).reshape(len(path_id), reps, HORIZON - 1)
    return demand_seed, lead_seed, future


def branch_costs(rules, table, rows, time_step, bank, policy):
    """Run each physically distinct current order once, then use one common policy."""
    adjustments = rules.adjustments
    orders = np.maximum(0, table['history'][rows, -1, -1, None] + adjustments)
    demand_seed, lead_seed, future = (value[table['path_id'][rows]] for value in bank)
    n, reps = demand_seed.shape
    unique = np.concatenate((np.ones((n, 1), dtype=bool), np.diff(orders, axis=1) != 0), axis=1)
    alias = np.cumsum(unique, axis=1) - 1 + (unique.sum(axis=1).cumsum() - unique.sum(axis=1))[:, None]
    row_idx, action_idx = np.nonzero(unique)
    sample = np.repeat(row_idx, reps)
    action = np.repeat(action_idx, reps)
    draw = np.tile(np.arange(reps), len(row_idx))
    chosen = rows[sample]
    opening = Snapshot(time_step, *(
        np.moveaxis(table[key][chosen], 0, -1) if key in STAGE_FIRST else table[key][chosen]
        for key in STATE_FIELDS
    ))
    end = time_step + HORIZON
    demand = np.zeros((end, len(sample)), dtype=np.uint8)
    demand[time_step] = table['current_demand'][chosen]
    demand[time_step + 1:] = future[sample, draw].T
    events = rules.lead_events(end, lead_seed[sample, draw])
    sim = Simulation(rules, demand, events, opening)
    if not np.array_equal(sim.history, opening.history) or not np.array_equal(sim.sterman, opening.sterman):
        raise ValueError('Snapshot restore changed history or the factual partner configuration')
    cost, supply = np.zeros_like(sim.il), np.zeros((len(WINDOWS), len(sample)))
    for offset in range(HORIZON):
        period = sim.step(policy, forced_adjustment=adjustments[action] if offset == 0 else None)
        if offset == 0:
            np.testing.assert_array_equal(period.order[WAREHOUSE], orders[sample, action])
        cost += period.cost
        for j, (lo, hi) in enumerate(WINDOWS):
            if lo <= offset <= hi:
                supply[j] += period.receipt[WAREHOUSE]
    return (cost.T.reshape(-1, reps, 4)[alias].astype(np.float32),
            supply.T.reshape(-1, reps, len(WINDOWS))[alias[:, 2]].astype(np.float32))


def score(stage_cost, candidates, action_index):
    """Select on the first half and score only on the second, preserving signed regret."""
    cost = stage_cost.sum(axis=-1, dtype=np.float64)
    half = cost.shape[-1] // 2
    if half < 2 or cost.shape[-1] % 2:
        raise ValueError('Need two equal draw sets with at least two draws each')
    reference = cost[..., :half].mean(axis=-1).argmin(axis=1)
    lane = np.arange(len(cost))
    heldout = cost[..., half:]
    by_model = heldout[lane[:, None], action_index]
    reference_cost = heldout[lane, reference]
    return {'reference_index': reference, 'reference_order': candidates[lane, reference],
            'selected_cost': by_model.mean(axis=-1), 'reference_cost': reference_cost.mean(axis=-1),
            'regret': (by_model - reference_cost[:, None]).mean(axis=-1)}


def monte_carlo(brain, table, max_path, times, reps):
    rules = Rules(brain.config)
    rows = np.flatnonzero(table['path_id'] < max_path)
    costs = np.empty((len(rows), len(rules.adjustments), reps, 4), dtype=np.float32)
    supply = np.empty((len(rows), reps, len(WINDOWS)), dtype=np.float32)
    seeds = []
    for t in times:
        bank = draw_bank(np.arange(max_path), t, reps)
        seeds.append(bank[:2])
        group = np.flatnonzero(table['time'][rows] == t)
        for start in range(0, len(group), WIDTH):
            chunk = group[start:start + WIDTH]
            costs[chunk], supply[chunk] = branch_costs(
                rules, table, rows[chunk], t, bank, lambda history: brain.action_scores(history).argmax(axis=1))
    return {'row': rows, 'stage_cost': costs, 'supply_draws': supply,
            'demand_seed': np.stack([demand for demand, _ in seeds]),
            'lead_seed': np.stack([lead for _, lead in seeds]),
            'times': times, **score(costs, table['candidate_order'][rows], table['action_index'][rows])}


def run_seed(args, seed, smoke=False):
    t0 = time.monotonic()
    output = args.root / ('smoke' if smoke else 'policy') / f's{seed}.npz'
    records = records_for(args, seed)
    inputs = {'design': file_hash(args.root / 'design.json'),
              'demand': file_hash(args.root / 'demand_manifest.json'),
              'source': file_hash(Path(__file__)),
              'checkpoints': {m: records[m]['weights_sha256'] for m in METHODS}}
    identity = json.dumps(inputs, sort_keys=True)
    if output.is_file():
        with np.load(output, allow_pickle=False) as existing:
            if existing['identity'].item() != identity:
                raise ValueError(f'Input lock differs: {output}')
        return
    demand = (load_split(args.prior / 'splits', 'validation')[:1] if smoke
              else read_demand(args.root)[:B_PATHS])
    times, reps = ((44,), 8) if smoke else (TIMES, DRAWS)

    batches = []
    for method in COLLECTORS:
        with frozen(args.prior, f'{method}-s{seed}', records[method]) as (_, brain):
            batches.extend(collect(brain, demand, times))
    table = {key: np.concatenate([row[key] for row in batches]) for key in batches[0]}
    table['snapshot_id'] = np.arange(len(table['path_id']))
    table['method'] = np.array(METHODS)
    table['demand'] = demand
    q = []
    for method in METHODS:
        with frozen(args.prior, f'{method}-s{seed}', records[method]) as (_, brain):
            q.append(brain.action_scores(table['history']))
            adjust = Rules(brain.config).adjustments
            np.testing.assert_array_equal(adjust, [-2, -1, 0, 1, 2])
    table['q_values'] = np.stack(q, axis=1)
    if not np.isfinite(table['q_values']).all():
        raise ValueError('Non-finite Q values')
    table['action_index'] = table['q_values'].argmax(axis=-1)
    table['adjustment'] = adjust[table['action_index']]
    incoming = table['history'][:, -1, -1, None]
    table['candidate_order'] = np.maximum(0, incoming + adjust)
    table['order'] = np.maximum(0, incoming + table['adjustment'])
    table['inventory_position'] = table['il'][:, WAREHOUSE] + table['oo'][:, WAREHOUSE]
    table['inventory_position_less_arrival'] = table['inventory_position'] - incoming[:, 0]

    mc = {}
    for label, method, limit in (('primary', 'mixed', C_PATHS), ('sensitivity', 'supply_joint', SENS_PATHS)):
        with frozen(args.prior, f'{method}-s{seed}', records[method]) as (_, brain):
            result = monte_carlo(brain, table, min(limit, len(demand)), times, reps)
            mc.update({f'{label}_{key}': value for key, value in result.items()})
    write_npz(output, **table, **mc, identity=identity, seed=seed)
    print(f'seed={seed} snapshots={len(table["path_id"])} primary={len(mc["primary_row"])} '
          f'sensitivity={len(mc["sensitivity_row"])} seconds={time.monotonic() - t0:.1f}', flush=True)
