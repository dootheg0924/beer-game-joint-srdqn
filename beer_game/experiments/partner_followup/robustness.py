"""Distributor-only replay under multiple existing Mixed checkpoints."""
import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import collect, derived_seed, write_npz
from beer_game.experiments.partner_diagnostics.identify import fit_predict
from beer_game.experiments.partner_diagnostics.simulation import (
    Rules, Simulation, Snapshot, simulator_config,
)
from .shared import SEED, TIMES, checkpoint_record, frozen_brain, greedy, load, lock_run

COMMON_HORIZON = 24
WARMUP = 40
DIST = 2
BLOCK = 64


def snapshot_chunk(snapshots, start, size=8):
    return {key: values[..., start:start + size] if key in ('il', 'oo', 'ao', 'shipments')
            else values[start:start + size] for key, values in snapshots.items() if values.ndim}


def distributor_costs(rules, snapshots, mixed_action, fixed_horizon, reps):
    """Use the same demand stream as A. Store the full tail for the first 64 draws."""
    n = len(snapshots['snapshot_id'])
    t = int(snapshots['time_step'][0])
    horizon = rules.config.Ttest
    if t + fixed_horizon > horizon or reps < BLOCK or reps % BLOCK:
        raise ValueError('Fixed horizon and replication count are incompatible with the snapshot')
    actions = rules.adjustments
    seeds = np.array([[derived_seed(SEED, 1, int(path), t, r) for r in range(reps)]
                      for path in snapshots['demand_path_id']], dtype=np.uint64)
    lead_seeds = np.array([[derived_seed(SEED, 2, int(path), t, r) for r in range(reps)]
                           for path in snapshots['demand_path_id']], dtype=np.uint64)
    fixed = np.empty((n, 2, len(actions), reps), dtype=np.float32)
    remaining = np.empty((n, 2, len(actions), BLOCK), dtype=np.float32)
    sample, policy, action, replicate = np.indices((n, 2, len(actions), BLOCK)).reshape(4, -1)
    sterman = snapshots['sterman'][sample].copy()
    sterman[:, DIST] = policy == 1
    state = Snapshot(t, snapshots['il'][:, sample], snapshots['oo'][:, sample],
                     snapshots['ao'][:, :, sample], snapshots['shipments'][:, :, sample],
                     snapshots['history'][sample], sterman)
    shape = n, 2, len(actions), BLOCK
    for start in range(0, reps, BLOCK):
        end = start + BLOCK
        stop = horizon if start == 0 else t + fixed_horizon
        demand = np.zeros((stop, n, BLOCK), dtype=np.uint8)
        demand[t] = snapshots['current_demand'][:, None]
        for s in range(n):
            for r, seed in enumerate(seeds[s, start:end]):
                demand[t + 1:, s, r] = np.random.default_rng(seed).integers(
                    0, 3, size=horizon - t - 1, dtype=np.uint8)[:stop - t - 1]
        events = rules.lead_events(stop, lead_seeds[sample, start + replicate])
        sim = Simulation(rules, demand[:, sample, replicate], events, state)
        total = np.zeros(len(sample))
        for period in range(t, stop):
            row = sim.step(mixed_action, forced_adjustment=actions[action] if period == t else None)
            total += row.cost.sum(axis=0)
            if sim.time == t + fixed_horizon:
                fixed[..., start:end] = total.reshape(shape)
        if start == 0:
            remaining[:] = total.reshape(shape)
    return {
        'fixed_cost': fixed, 'remaining_cost': remaining, 'future_demand_seed': seeds,
        'snapshot_id': snapshots['snapshot_id'], 'time_step': snapshots['time_step'],
        'demand_path_id': snapshots['demand_path_id'],
        'partner_combination': snapshots['partner_combination'], 'candidate_order': np.maximum(
            0, snapshots['history'][:, -1, -1, None] + actions),
    }


def warm_paths(paths):
    """Use independent prefixes and keep the entire evaluation demand and path split."""
    prefixes = np.stack([np.random.default_rng(derived_seed(SEED, 7, int(path))).integers(
        0, 3, size=WARMUP, dtype=np.uint8) for path in paths['demand_path_id']])
    return {**paths, 'demand': np.concatenate([prefixes, paths['demand']], axis=1)}


def run_seed(prior, directory, checkpoint, seed, reps, workers, smoke=False):
    paths = load(prior / 'paths.npz')
    verify_source = {'manifest_sha256': file_hash(prior / 'manifest.json'),
                     'paths_sha256': file_hash(prior / 'paths.npz'), 'input': str(prior),
                     'checkpoint': checkpoint_record(checkpoint, 'mixed', seed), 'reps': reps,
                     'workers': workers, 'fixed_horizon': COMMON_HORIZON, 'warmup': WARMUP, 'smoke': smoke}
    lock_run(directory / 'manifest.json', verify_source)
    rules = Rules(simulator_config(SEED, paths['demand'].shape[1]))
    base_rollouts = directory / 'cold.npz'
    warm_rollouts = directory / 'warm.npz'
    source_4 = seed == 4 and not smoke
    metadata = {}
    with frozen_brain(checkpoint, workers) as brain:
        policy = greedy(brain)
        if source_4:
            cold = load(prior / 'rollouts' / 'mixed.npz')
            for t in TIMES:
                metadata[t] = load(prior / 'snapshots' / f'mixed-{t:04}.npz')
        elif base_rollouts.exists() and all((directory / f'snapshot-{t}.npz').exists() for t in TIMES):
            cold = load(base_rollouts)
            metadata = {t: load(directory / f'snapshot-{t}.npz') for t in TIMES}
        else:
            cold, metadata = collect(rules, paths, 'mixed', policy, list(TIMES))
            write_npz(base_rollouts, **cold)
            for t, snapshot in metadata.items():
                write_npz(directory / f'snapshot-{t}.npz', **snapshot)
        if not warm_rollouts.exists():
            warm = warm_paths(paths)
            warm_rules = Rules(simulator_config(SEED, warm['demand'].shape[1]))
            dataset, _ = collect(warm_rules, warm, 'mixed', policy, [])
            for key in ('observations', 'warehouse_orders'):
                dataset[key] = dataset[key][:, WARMUP:]
            write_npz(warm_rollouts, **dataset)
        for t in TIMES:
            snapshots = metadata[t]
            n = min(8, len(snapshots['snapshot_id'])) if smoke else len(snapshots['snapshot_id'])
            for start in range(0, n, 8):
                output = directory / 'decision' / f'{t:03}-{start:04}.npz'
                if output.exists():
                    continue
                result = distributor_costs(rules, snapshot_chunk(snapshots, start), policy, COMMON_HORIZON, reps)
                if source_4:
                    prior_a = load(prior / 'decision' / f'mixed-{t:04}-{start:04}.npz')
                    np.testing.assert_array_equal(result['snapshot_id'], prior_a['snapshot_id'])
                    np.testing.assert_array_equal(result['future_demand_seed'][:, :BLOCK],
                                                  prior_a['future_demand_seed'])
                    np.testing.assert_array_equal(result['remaining_cost'], prior_a['cost'][:, 1, 1].sum(axis=-1))
                write_npz(output, **result)
            print(f'Mixed seed {seed} · Distributor t={t}', flush=True)
    classifier_seed = derived_seed(SEED, 3, 1, 1, 10) % 2**32
    for mode, source in (('cold', cold), ('warm', load(warm_rollouts))):
        output = directory / f'identify-{mode}.npz'
        if output.exists():
            continue
        if source_4 and mode == 'cold':
            result = load(prior / 'identify' / 'mixed-distributor-10.npz')
        else:
            result = fit_predict(source, 'distributor', 10, classifier_seed, 4, workers)
        write_npz(output, **result)
        print(f'Mixed seed {seed} · Distributor probe {mode}', flush=True)
