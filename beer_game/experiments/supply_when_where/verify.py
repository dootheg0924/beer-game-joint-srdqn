"""Independent scalar, no-switch, forecast timing, and replay checks."""
import json

import numpy as np

from beer_game.experiments.demand import file_hash, load_split
from beer_game.experiments.local_supply_auxiliary.model import SupplyGame, tf
from beer_game.experiments.local_supply_auxiliary.replay import WINDOWS
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.partner_diagnostics.simulation import Rules, Simulation, sterman_flags
from beer_game.simulator.layout import COMBINATIONS, POLICY, WAREHOUSE

from .common import read_npz
from .inputs import frozen
from .rollout import SCENARIOS, TRACE_STAGES, Scenario, collect, finish, new_trace, simulate


class ReferenceGame(SupplyGame):
    """Use the unmodified scalar transition with one fixed-policy intervention."""
    intervention = None
    at = 50

    def getAction(self, stage):
        if self.intervention is not None and self.curTime == self.at and stage == self.intervention.stage:
            label = self.intervention.terminal[self.intervention.letter]
            self.players[stage].compTypeTest = POLICY[label]
        super().getAction(stage)


def scalar(game, path, initial, scenario=None):
    game.set_partners(initial)
    game.intervention = scenario
    game.resetGame(path, 'test')
    wh = game.players[WAREHOUSE]
    brain = wh.brain
    trace = new_trace(1, len(path), brain.auxiliary)
    game.period_shipments = np.zeros(4)
    for t in range(len(path)):
        trace['opening_il'][0, t] = [p.IL for p in game.players]
        trace['opening_oo'][0, t] = [p.OO for p in game.players]
        trace['observation'][0, t] = wh.getCurState(t)
        if brain.auxiliary:
            trace['prediction'][0, t] = brain.frozen_outputs(brain.currentState[None])[1][0]
        game.handelAction()
        trace['adjustment'][0, t] = game.config.actionList[np.argmax(wh.action)] * game.config.action_step
        trace['order'][0, t] = [p.hist2[-1][5] for p in game.players]
        trace['arrival_order'][0, t] = [p.AO[t] for p in game.players]
        before = game.episode_cost.copy()
        game.next()
        trace['cost'][0, t] = game.episode_cost - before
        trace['receipt'][0, t] = [p.AS[t] for p in game.players]
        trace['shipment'][0, t] = game.period_shipments
        trace['closing_il'][0, t] = [p.IL for p in game.players]
        trace['closing_oo'][0, t] = [p.OO for p in game.players]
        brain.train(wh.nextObservation, wh.action, wh.curReward, game.curTime == game.T, 'test')
    return trace


def check_scalar(game, archived, demand, rng):
    n = len(demand)
    cases = [('static', int(rng.integers(len(COMBINATIONS))), None)]
    for target in ('retailer', 'distributor'):
        for direction in ('B->S', 'S->B'):
            indices = [i for i, row in enumerate(SCENARIOS) if (row.target, row.direction) == (target, direction)]
            i = int(rng.choice(indices))
            cases.append(('switch', i, SCENARIOS[i]))
    max_error = 0.
    for mode, i, scenario in cases:
        path = int(rng.integers(n))
        initial = COMBINATIONS[i] if scenario is None else scenario.initial
        record = scalar(game, demand[path], initial, scenario)
        for key in (*TRACE_STAGES, 'observation', 'adjustment'):
            np.testing.assert_array_equal(record[key][0], archived[f'{mode}_{key}'][i * n + path],
                                          err_msg=f'{game.config.warehouse_model} {mode} {initial} path={path} {key}')
        if 'prediction' in record:
            previous = archived[f'{mode}_prediction'][i * n + path]
            np.testing.assert_allclose(previous, record['prediction'][0], atol=2e-5, rtol=2e-6)
            max_error = max(max_error, float(np.max(np.abs(previous - record['prediction'][0]))))
    return len(cases), max_error


def physical_archive(archive):
    n = len(archive['demand'])
    switch = int(archive['switch_at'])
    linked = archive['coupled']
    arrays = {}
    targets = 0
    for label in ('static', 'switch'):
        a = {key.removeprefix(f'{label}_'): val for key, val in archive.items() if key.startswith(f'{label}_')}
        arrays[label] = a
        for name, expected in (
            ('closing_il', a['opening_il'] + a['receipt'] - a['arrival_order']),
            ('closing_oo', a['opening_oo'] + a['order'] - a['receipt']),
            ('shipment', np.minimum(np.maximum(a['opening_il'], 0) + a['receipt'],
                                    np.maximum(-a['opening_il'], 0) + a['arrival_order'])),
            ('cumulative_cost', a['cost'].cumsum(axis=1)),
        ):
            np.testing.assert_array_equal(a[name], expected)
        np.testing.assert_array_equal(a['cost'].sum(axis=1), a['cumulative_cost'][:, -1])
        np.testing.assert_array_equal(a['observation'][:, 1:, 3], a['receipt'][:, :-1, WAREHOUSE])
        np.testing.assert_array_equal(a['terminal_observation'][:, 3], a['receipt'][:, -1, WAREHOUSE])
        if 'prediction' in a:
            for j, (first, last) in enumerate(WINDOWS):
                n_time = a['target'].shape[1]
                valid = np.arange(n_time) + last < n_time
                np.testing.assert_array_equal(a['mask'][:, j], valid)
                for t in np.flatnonzero(valid):
                    np.testing.assert_array_equal(a['target'][:, t, j], a['receipt'][
                        :, t + first:t + last + 1, WAREHOUSE].sum(axis=1))
                np.testing.assert_array_equal(a['prediction_error'][:, valid, j],
                                              a['prediction'][:, valid, j] - a['target'][:, valid, j])
                assert np.isnan(a['prediction_error'][:, ~valid, j]).all()
                targets += int(valid.sum()) * len(a['target'])
    for key in (*TRACE_STAGES, 'observation', 'adjustment', 'cumulative_cost'):
        np.testing.assert_array_equal(arrays['switch'][key][:, :switch], arrays['static'][key][linked, :switch])
    for key in ('opening_il', 'opening_oo', 'observation', 'adjustment', 'arrival_order', 'receipt'):
        np.testing.assert_array_equal(arrays['switch'][key][:, switch], arrays['static'][key][linked, switch])
    actual = arrays['switch']['order'][:, switch]
    counter = arrays['static']['order'][linked, switch]
    for i, case in enumerate(SCENARIOS):
        other = [k for k in range(4) if k != case.stage]
        group = slice(i * n, (i + 1) * n)
        np.testing.assert_array_equal(actual[group][:, other], counter[group][:, other])
    return targets


def original_static(brain, original, demand):
    n, horizon = demand.shape
    rules = Rules(brain.config)
    combos = np.repeat(COMBINATIONS, n)
    sim = Simulation.start(rules, np.tile(demand.T, (1, len(COMBINATIONS))),
                           rules.lead_events(horizon, np.full(len(combos), brain.config.seed)),
                           sterman_flags(combos))
    trace = new_trace(len(combos), horizon, brain.auxiliary)
    simulate(sim, horizon, trace, brain)
    finish(trace, sim)
    np.testing.assert_array_equal(trace['cost'].mean(axis=1, dtype=np.float64), original['stage_cost'])
    wh = trace['order'][..., WAREHOUSE]
    il = trace['closing_il'][..., WAREHOUSE]
    operations = np.stack((np.maximum(il, 0), np.maximum(-il, 0), wh, wh ** 2, trace['receipt'][..., WAREHOUSE]),
                          axis=-1).mean(axis=1, dtype=np.float64)
    np.testing.assert_array_equal(operations, original['operations'])
    if brain.auxiliary:
        for field in ('prediction', 'target', 'mask'):
            np.testing.assert_array_equal(trace[field], original[field])
    return trace


def verification(prior, raw, summary, smoke=False):
    manifest = json.loads((raw / 'checkpoint_manifest.json').read_text())['cases']
    old_demand = None if smoke else load_split(prior / 'splits', 'final')
    rng = np.random.default_rng(8681)
    checks = {'checkpoint_count': 0, 'scalar_cases': 0, 'scalar_periods': 0, 'max_scalar_prediction_difference': 0.,
              'original_final_episodes_exact': 0, 'original_action_and_receipt_cases': 0, 'valid_targets_checked': 0,
              'paired_episodes_checked': 0, 'full_archive_deterministic_replays': 0, 'no_switch_zero_episodes': 0}
    for name, entry in manifest.items():
        if smoke and entry['training_seed'] != 4:
            continue
        archive = read_npz(raw / ('smoke' if smoke else 'trajectories') / f'{name}.npz')
        assert archive['run_sha256'].item() == file_hash(raw / 'run.json')
        checks['valid_targets_checked'] += physical_archive(archive)
        checks['paired_episodes_checked'] += len(archive['coupled'])
        with frozen(prior, name, entry, ReferenceGame) as (game, brain):
            variables = brain.session.graph.get_collection(tf.GraphKeys.GLOBAL_VARIABLES)
            before = brain.session.run(variables)
            n, max_error = check_scalar(game, archive, archive['demand'], rng)
            checks['scalar_cases'] += n
            checks['scalar_periods'] += n * archive['demand'].shape[1]
            checks['max_scalar_prediction_difference'] = max(checks['max_scalar_prediction_difference'], max_error)
            if smoke:
                for prefix, trial in zip(('static', 'switch'), collect(brain, archive['demand'])[:2], strict=True):
                    for field, value in trial.items():
                        np.testing.assert_array_equal(value, archive[f'{prefix}_{field}'])
                checks['full_archive_deterministic_replays'] += 1
                identity = tuple(Scenario(combo, combo, 'retailer', 0, 0) for combo in COMBINATIONS)
                a, b = collect(brain, archive['demand'], scenarios=identity)[:2]
                for field, values in a.items():
                    np.testing.assert_array_equal(values, b[field])
                checks['no_switch_zero_episodes'] += len(a['cost'])
            else:
                record = original_static(brain, read_npz(prior / 'main' / name / 'final.npz'), old_demand)
                checks['original_final_episodes_exact'] += len(record['cost'])
                c, p = int(rng.integers(8)), int(rng.integers(len(old_demand)))
                reference = scalar(game, old_demand[p], COMBINATIONS[c])
                for key in ('adjustment', 'order', 'receipt'):
                    np.testing.assert_array_equal(reference[key][0], record[key][c * len(old_demand) + p])
                checks['original_action_and_receipt_cases'] += 1
            for x, y in zip(before, brain.session.run(variables), strict=True):
                np.testing.assert_array_equal(x, y)
            assert len(brain.replayMemory) == 0 and not brain.normalizer_fitted
        checks['checkpoint_count'] += 1
    filename = 'smoke_verification.json' if smoke else 'frozen_verification.json'
    write_json(raw / filename, checks)
    if not smoke:
        evidence(raw, summary)
    print(checks, flush=True)
    return checks


def evidence(raw, summary):
    manifest = json.loads((raw / 'checkpoint_manifest.json').read_text())['cases']
    files = {}
    for key in manifest:
        path = raw / 'trajectories' / f'{key}.npz'
        files[path.name] = {'sha256': file_hash(path), 'size_bytes': path.stat().st_size}
    source = {'run_sha256': file_hash(raw / 'run.json'), 'static_episodes': 20 * 8 * 256,
              'switching_episodes': 20 * 16 * 256, 'files': files}
    write_json(raw / 'trajectory_manifest.json', source)
    write_json(summary / 'trajectory_manifest.json', source)
    publish_checks(raw, summary)


def publish_checks(raw, summary):
    stages = (('a1', 'a1_verification.json'), ('smoke', 'smoke_verification.json'),
              ('full', 'frozen_verification.json'), ('export', 'export_verification.json'),
              ('independent_full_replay', 'replay_verification.json'))
    checks = {stage: json.loads((raw / name).read_text()) for stage, name in stages if (raw / name).exists()}
    write_json(summary / 'verification.json', checks)


def compare_replay(raw, replay, summary):
    if file_hash(raw / 'run.json') != file_hash(replay / 'run.json'):
        raise ValueError('The repeated run used different prepared inputs or source')
    files = json.loads((raw / 'trajectory_manifest.json').read_text())['files']
    exact_files, exact_arrays = 0, 0
    for filename, entry in files.items():
        original, repeated = [root / 'trajectories' / filename for root in (raw, replay)]
        if entry['sha256'] != file_hash(original):
            raise ValueError(f'Original trajectory changed: {filename}')
        if file_hash(repeated) == entry['sha256']:
            with np.load(original, allow_pickle=False) as source:
                exact_arrays += len(source.files)
            exact_files += 1
            continue
        with np.load(original, allow_pickle=False) as left, np.load(repeated, allow_pickle=False) as right:
            if set(left.files) != set(right.files):
                raise ValueError(f'Array keys differ: {filename}')
            for key in left.files:
                np.testing.assert_array_equal(left[key], right[key], err_msg=f'{filename} / {key}')
                exact_arrays += 1
    checks = {'archives_compared': len(files), 'byte_identical_archives': exact_files,
              'exact_arrays': exact_arrays}
    write_json(raw / 'replay_verification.json', checks)
    publish_checks(raw, summary)
    print(checks, flush=True)
