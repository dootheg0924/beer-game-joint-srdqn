"""Check frozen policies, opening-state alignment and paired branch evidence."""
import numpy as np

from beer_game.evaluation.trajectory import capture
from beer_game.experiments.demand import file_hash, load_split
from beer_game.experiments.local_supply_auxiliary.evaluate import evaluate
from beer_game.experiments.local_supply_auxiliary.model import SupplyGame
from beer_game.experiments.local_supply_auxiliary.replay import WINDOWS
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.partner_diagnostics.simulation import MIXED, Rules, sterman_flags
from beer_game.experiments.partner_diagnostics.verify import ScalarCounterfactual
from beer_game.experiments.supply_when_where.common import read_npz
from beer_game.experiments.supply_when_where.inputs import frozen
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .inputs import B_PATHS, COLLECTORS, HORIZON, METHODS, records_for
from .policy import STAGE_FIRST, STATE_FIELDS, draw_bank, score
from .supply import SUFFIX, future_demand


class ReferenceGame(ScalarCounterfactual, SupplyGame):
    intervention_time = -1


def audit_snapshots(table, smoke):
    history = table['history']
    il = table['il'][:, WAREHOUSE]
    oo = table['oo'][:, WAREHOUSE]
    incoming = table['ao'][:, 0, WAREHOUSE]
    expected = np.column_stack((np.maximum(0, -il), np.maximum(0, il), oo,
                                table['recent_receipts'][:, -1], incoming))
    np.testing.assert_array_equal(history[:, -1], expected)
    np.testing.assert_array_equal(history[:, -4:, 3], table['recent_receipts'])
    np.testing.assert_array_equal(table['sterman'], sterman_flags(table['partner']))
    np.testing.assert_array_equal(table['inventory_position'], il + oo)
    np.testing.assert_array_equal(table['inventory_position_less_arrival'], il + oo - incoming)
    np.testing.assert_array_equal(table['action_index'], table['q_values'].argmax(axis=-1))
    np.testing.assert_array_equal(table['adjustment'], table['action_index'] - 2)
    np.testing.assert_array_equal(table['order'], np.maximum(0, incoming[:, None] + table['adjustment']))
    keys = set(zip(table['collector'], table['time'], table['path_id'], table['partner'], strict=True))
    expected_keys = {(collector, time, path, partner) for collector in COLLECTORS
                     for time in ((44,) if smoke else (12, 44, 76))
                     for path in range(1 if smoke else B_PATHS) for partner in COMBINATIONS}
    assert keys == expected_keys and len(keys) == len(history)


def audit_mc(table):
    for label in ('primary', 'sensitivity'):
        mc = {name.removeprefix(f'{label}_'): val for name, val in table.items() if name.startswith(f'{label}_')}
        half = mc['stage_cost'].shape[2] // 2
        for stream in ('demand_seed', 'lead_seed'):
            seeds = mc[stream]
            assert np.unique(seeds).size == seeds.size
            assert not np.intersect1d(seeds[..., :half], seeds[..., half:]).size
        for i, t in enumerate(mc['times']):
            bank = draw_bank(np.arange(mc['demand_seed'].shape[1]), int(t), 2 * half)
            np.testing.assert_array_equal(bank[0], mc['demand_seed'][i])
            np.testing.assert_array_equal(bank[1], mc['lead_seed'][i])
        assert not np.intersect1d(mc['demand_seed'], mc['lead_seed']).size
        candidates = table['candidate_order'][mc['row']]
        aliases = candidates[:, 1:] == candidates[:, :-1]
        np.testing.assert_array_equal(mc['stage_cost'][:, 1:][aliases], mc['stage_cost'][:, :-1][aliases])
        for key, expected in score(mc['stage_cost'], candidates, table['action_index'][mc['row']]).items():
            np.testing.assert_array_equal(mc[key], expected)
    for i, t in enumerate(table['primary_times']):
        max_paths = table['sensitivity_demand_seed'].shape[1]
        for stream in ('demand_seed', 'lead_seed'):
            np.testing.assert_array_equal(table[f'primary_{stream}'][i, :max_paths],
                                          table[f'sensitivity_{stream}'][i])


def verify_scalar_collection(game, table, method, index):
    checked = 0
    for combo in (COMBINATIONS[0], COMBINATIONS[-1]):
        game.set_partners(combo)
        game.intervention_time = -1
        record = capture(game, table['demand'][0])
        keep = np.flatnonzero((table['partner'] == combo) & (table['collector'] == method) & (table['path_id'] == 0))
        t = table['time'][keep]
        for scalar, batch in (('history', 'history'), ('pre_il', 'il'), ('pre_oo', 'oo')):
            np.testing.assert_array_equal(record[scalar][t], table[batch][keep])
        np.testing.assert_array_equal(record['action_index'][t], table['action_index'][keep, index])
        np.testing.assert_array_equal(record['order'][t, WAREHOUSE], table['order'][keep, index])
        lag = np.arange(4, 0, -1)
        np.testing.assert_array_equal(record['receipt'][t[:, None] - lag, WAREHOUSE],
                                      table['recent_receipts'][keep])
        checked += len(keep)
    return checked


def verify_scalar_branches(game, table, label):
    count = 0
    rows = table[f'{label}_row']
    draws = table[f'{label}_stage_cost'].shape[2]
    horizon = game.config.Ttest
    for i, t in enumerate(table[f'{label}_times']):
        candidates = np.flatnonzero(table['time'][rows] == t)
        for slot in (candidates[0], candidates[-1]):
            row = rows[slot]
            path_id = table['path_id'][row]
            combo = str(table['partner'][row])
            snapshot = {key: (np.moveaxis(table[key][row:row + 1], 0, -1) if key in STAGE_FIRST
                              else table[key][row:row + 1]) for key in STATE_FIELDS}
            snapshot.update(time_step=np.array([t]), partner_combination=[combo])
            bank = draw_bank(np.array([path_id]), int(t), draws)
            game.config.Ttest = int(t) + HORIZON
            for draw in (0, draws - 1):
                demand = np.zeros(game.config.Ttest, dtype=np.uint8)
                demand[t] = table['current_demand'][row]
                demand[t + 1:] = bank[2][0, draw]
                for action in range(5):
                    # Preserve the distributor label in the existing scalar restore helper.
                    game.rng.seed(int(bank[1][0, draw]))
                    stage_cost, _ = game.branch(snapshot, demand, 2, combo[1], MIXED, action)
                    np.testing.assert_array_equal(stage_cost, table[f'{label}_stage_cost'][slot, action, draw])
                    if action == 2:
                        receipts = game.players[WAREHOUSE].AS
                        expected = [receipts[t + lo:t + hi + 1].sum() for lo, hi in WINDOWS]
                        np.testing.assert_array_equal(expected, table[f'{label}_supply_draws'][slot, draw])
                    count += 1
    game.config.Ttest = horizon
    return count


def verify_supply(game, table, context):
    rows = context['row']
    np.testing.assert_array_equal(rows, table['primary_row'])
    assert context['draws'].shape == (len(rows), context['seeds'].shape[-1], len(WINDOWS))
    np.testing.assert_array_equal(context['draws'].mean(axis=1), context['mean'])
    assert np.unique(context['seeds']).size == context['seeds'].size
    for name in ('primary_demand_seed', 'primary_lead_seed'):
        assert not np.intersect1d(context['seeds'], table[name]).size
    horizon = game.config.Ttest
    count = 0
    for i, t in enumerate(table['primary_times']):
        keep = np.flatnonzero(table['time'][rows] == t)
        for slot in (keep[0], keep[-1]):
            row = rows[slot]
            combo = str(table['partner'][row])
            snapshot = {key: (np.moveaxis(table[key][row:row + 1], 0, -1) if key in STAGE_FIRST
                              else table[key][row:row + 1]) for key in STATE_FIELDS}
            snapshot.update(time_step=np.array([t]), partner_combination=[combo])
            game.config.Ttest = int(t) + SUFFIX + 1
            for draw in (0, context['seeds'].shape[-1] - 1):
                path = table['path_id'][row]
                seed, future = future_demand(path, t, draw)
                assert seed == context['seeds'][i, path, draw]
                demand = np.zeros(game.config.Ttest, dtype=np.uint8)
                demand[t] = table['current_demand'][row]
                demand[t + 1:] = future
                game.branch(snapshot, demand, 2, combo[1], MIXED, 2)
                receipts = game.players[WAREHOUSE].AS
                expected = [receipts[t + lo:t + hi + 1].sum() for lo, hi in WINDOWS]
                np.testing.assert_array_equal(expected, context['draws'][slot, draw])
                count += 1
    game.config.Ttest = horizon
    return count


def verify(args, seed):
    records = records_for(args, seed)
    smoke = read_npz(args.root / 'smoke' / f's{seed}.npz')
    full_path = args.root / 'policy' / f's{seed}.npz'
    full = read_npz(full_path) if full_path.is_file() else None
    context_path = args.root / 'context' / f's{seed}.npz'
    context = read_npz(context_path) if context_path.is_file() else None
    if context is not None:
        assert context['policy_sha256'].item() == file_hash(full_path)
    tables = [smoke] if full is None else [smoke, full]
    for index, table in enumerate(tables):
        audit_snapshots(table, smoke=index == 0)
        audit_mc(table)
    checks = {'seed': seed, 'scalar_opening_states': 0, 'scalar_counterfactual_branches': 0,
              'original_final_episodes_exact': 0, 'common_state_scores': 0, 'scalar_supply_cases': 0,
              'snapshot_and_mc_tables_checked': len(tables)}
    for m, method in enumerate(METHODS):
        name = f'{method}-s{seed}'
        with frozen(args.prior, name, records[method], ReferenceGame) as (game, brain):
            rules = Rules(brain.config)
            np.testing.assert_array_equal(rules.low, rules.high)  # Scalar draws are fixed in this study.
            variables = brain.session.graph.get_collection('variables')
            weights = brain.session.run(variables)
            for table in tables:
                np.testing.assert_array_equal(brain.action_scores(table['history']), table['q_values'][:, m])
                checks['common_state_scores'] += len(table['time'])
                if method in COLLECTORS:
                    checks['scalar_opening_states'] += verify_scalar_collection(game, table, method, m)
                if method in ('mixed', 'supply_joint'):
                    label = 'primary' if method == 'mixed' else 'sensitivity'
                    checks['scalar_counterfactual_branches'] += verify_scalar_branches(game, table, label)
                    game.intervention_time = -1
            if method == 'mixed' and context is not None:
                checks['scalar_supply_cases'] = verify_supply(game, full, context)
                game.intervention_time = -1
            if full is not None:
                archive = args.prior / 'main' / name / 'final.npz'
                assert file_hash(archive) == records[method]['original_final_sha256']
                archived = read_npz(archive)
                replayed = evaluate(brain, load_split(args.prior / 'splits', 'final'), capture=True)
                for field, values in replayed.items():
                    np.testing.assert_array_equal(values, archived[field], err_msg=f'{name}: {field}')
                checks['original_final_episodes_exact'] += len(replayed['cost'])
            for before, after in zip(weights, brain.session.run(variables), strict=True):
                np.testing.assert_array_equal(before, after)
            assert not len(brain.replayMemory)
    write_json(args.root / 'verification' / f's{seed}.json', checks)
    print(checks, flush=True)
