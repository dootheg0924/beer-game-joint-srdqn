"""Estimate common-context deliveries on draws independent of action scoring."""
import json
from pathlib import Path

import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.local_supply_auxiliary.replay import WINDOWS
from beer_game.experiments.partner_diagnostics.data import derived_seed, write_npz
from beer_game.experiments.partner_diagnostics.simulation import Rules, Simulation, Snapshot
from beer_game.experiments.supply_when_where.common import read_npz
from beer_game.experiments.supply_when_where.inputs import frozen
from beer_game.simulator.layout import WAREHOUSE

from .inputs import records_for
from .policy import STAGE_FIRST, STATE_FIELDS, WIDTH

SUPPLY_SEED, REPS = 2026121303, 128
SUFFIX = max(hi for _, hi in WINDOWS)


def future_demand(path_id, t, draw):
    seed = derived_seed(SUPPLY_SEED, int(path_id), int(t), int(draw))
    return seed, np.random.default_rng(seed).integers(0, 3, size=SUFFIX, dtype=np.uint8)


def estimate_supply(brain, table):
    """At the common reference order AO + 0, then frozen Mixed."""
    rows = table['primary_row']
    times = table['primary_times']
    path_count = table['primary_demand_seed'].shape[1]
    rules = Rules(brain.config)
    np.testing.assert_array_equal(rules.low, rules.high)
    sums = np.zeros((len(rows), REPS, len(WINDOWS)), dtype=np.float32)
    seeds = np.empty((len(times), path_count, REPS), dtype=np.uint64)

    for i, t in enumerate(times):
        pairs = [future_demand(p, t, d) for p in range(path_count) for d in range(REPS)]
        seeds[i] = np.array([seed for seed, _ in pairs], dtype=np.uint64).reshape(path_count, REPS)
        future = np.stack([path for _, path in pairs]).reshape(path_count, REPS, SUFFIX)
        selected = np.flatnonzero(table['time'][rows] == t)
        for start in range(0, len(selected), WIDTH):
            chunk = selected[start:start + WIDTH]
            expanded = np.repeat(rows[chunk], REPS)
            draw = np.tile(np.arange(REPS), len(chunk))
            end = int(t) + SUFFIX + 1
            demand = np.zeros((end, len(expanded)), dtype=np.uint8)
            demand[t] = table['current_demand'][expanded]
            demand[t + 1:] = future[table['path_id'][expanded], draw].T
            opening = Snapshot(int(t), *(
                np.moveaxis(table[key][expanded], 0, -1) if key in STAGE_FIRST else table[key][expanded]
                for key in STATE_FIELDS
            ))
            lead = rules.lead_events(end, np.full(len(expanded), brain.config.seed))
            sim = Simulation(rules, demand, lead, opening)
            received = []
            for offset in range(SUFFIX + 1):
                result = sim.step(lambda history: brain.action_scores(history).argmax(axis=1),
                                  forced_adjustment=0 if offset == 0 else None)
                received.append(result.receipt[WAREHOUSE].copy())
            for j, (lo, hi) in enumerate(WINDOWS):
                sums[chunk, :, j] = np.sum(received[lo:hi + 1], axis=0).reshape(len(chunk), REPS)
    return rows, seeds, sums


def run_seed(args, seed):
    policy = args.root / 'policy' / f's{seed}.npz'
    out = args.root / 'context' / policy.name
    digest = file_hash(policy)
    source = file_hash(Path(__file__))
    if out.is_file():
        with np.load(out, allow_pickle=False) as archive:
            if archive['policy_sha256'].item() == digest and archive['source_sha256'].item() == source:
                return
            raise ValueError(f'Input lock differs: {out}')
    table = read_npz(policy)
    record = records_for(args, seed)['mixed']
    assert json.loads(table['identity'].item())['checkpoints']['mixed'] == record['weights_sha256']
    with frozen(args.prior, f'mixed-s{seed}', record) as (_, brain):
        rows, seeds, draws = estimate_supply(brain, table)
    write_npz(out, row=rows, seeds=seeds, draws=draws, mean=draws.mean(axis=1),
              policy_sha256=digest, source_sha256=source)
    print(f'seed={seed} independent supply states={len(rows)} draws={REPS}', flush=True)
