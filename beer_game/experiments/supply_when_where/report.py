"""Regenerate both analyses directly from the locked episode archives."""
import json

import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_json, write_npz

from . import a1
from .common import CONTRASTS, METHODS, SEEDS, read_npz
from .operations import (A_WINDOWS, B_WINDOWS, DAILY, forecast_a, period_values, period_windows,
                         state_rows, summarize_a)
from .rollout import SCENARIOS
from .switching import first_response, summary_b, switch_forecast


def export(prior, raw, summary):
    from .plots import render
    from .verify import publish_checks
    from beer_game.simulator.layout import COMBINATIONS

    output_a, output_b = [summary / folder for folder in ('experiment_a', 'experiment_b')]
    a1.run(prior, output_a, raw)
    manifest = json.loads((raw / 'trajectory_manifest.json').read_text())
    paths = np.load(raw / 'demand.npy', allow_pickle=False)
    n, horizon = paths.shape
    prefix = (len(METHODS), len(SEEDS))
    daily_shape = (horizon, len(DAILY))
    static_daily = np.empty((*prefix, len(COMBINATIONS), *daily_shape))
    switching = np.empty((*prefix, len(SCENARIOS), *daily_shape))
    controls = np.empty_like(switching)
    static_path = np.empty((*prefix, len(COMBINATIONS), n, len(A_WINDOWS), len(DAILY)), dtype=np.float64)
    switch_path = np.empty((*prefix, len(SCENARIOS), n, len(B_WINDOWS), len(DAILY)), dtype=np.float64)
    control_path = np.empty_like(switch_path)
    states, a_prediction, relations, b_prediction, responses = [], [], [], [], []
    for mi, method in enumerate(METHODS):
        for si, seed in enumerate(SEEDS):
            case = raw / 'trajectories' / f'{method}-s{seed}.npz'
            if file_hash(case) != manifest['files'][case.name]['sha256']:
                raise ValueError(f'Changed trajectory artifact: {case}')
            data = read_npz(case)
            assert data['run_sha256'].item() == manifest['run_sha256']
            assert (data['method'].item(), int(data['training_seed'])) == (method, seed)
            np.testing.assert_array_equal(data['demand'], paths)
            context = {'method': method, 'seed': seed}
            baseline = period_values(data, 'static')
            switched = period_values(data, 'switch')
            baseline_matched = baseline[data['coupled']]
            static_view = baseline.reshape(len(COMBINATIONS), n, *daily_shape)
            switch_view = switched.reshape(len(SCENARIOS), n, *daily_shape)
            control_view = baseline_matched.reshape(switch_view.shape)
            static_daily[mi, si] = static_view.mean(axis=1, dtype=np.float64)
            switching[mi, si] = switch_view.mean(axis=1, dtype=np.float64)
            controls[mi, si] = control_view.mean(axis=1, dtype=np.float64)
            static_path[mi, si] = period_windows(static_view, A_WINDOWS)
            switch_path[mi, si] = period_windows(switch_view, B_WINDOWS)
            control_path[mi, si] = period_windows(control_view, B_WINDOWS)
            states.extend(state_rows(data, baseline, context, n))
            predictions, correlations = forecast_a(data, baseline, context)
            a_prediction.extend(predictions)
            relations.extend(correlations)
            b_prediction.extend(switch_forecast(data, switched, baseline_matched, context, n))
            responses.extend(first_response(switch_view, control_view, context))

    derived = raw / 'derived'
    coordinates = {'method': METHODS, 'training_seed': SEEDS, 'demand_path_id': np.arange(n), 'metric': DAILY}
    pair = np.array([(METHODS.index(a), METHODS.index(b)) for a, b in CONTRASTS])
    contrast_names = [f'{a}-{b}' for a, b in CONTRASTS]
    increments = switch_path - control_path
    write_npz(derived / 'static_path_windows.npz', **coordinates, partners=COMBINATIONS,
              windows=A_WINDOWS, period_average=static_path, contrast=contrast_names,
              paired_period_average=static_path[pair[:, 0]] - static_path[pair[:, 1]])
    write_npz(derived / 'switching_path_windows.npz', **coordinates, scenario=[row.name for row in SCENARIOS],
              windows=B_WINDOWS, switched_period_average=switch_path, static_period_average=control_path,
              incremental_period_average=increments, contrast=contrast_names,
              paired_switching_cost=(switch_path[pair[:, 0], ..., 0] - switch_path[pair[:, 1], ..., 0]),
              paired_incremental_cost=(increments[pair[:, 0], ..., 0] - increments[pair[:, 1], ..., 0]))
    write_npz(derived / 'seed_period_profiles.npz', method=METHODS, training_seed=SEEDS, metric=DAILY,
              partners=COMBINATIONS, scenario=[row.name for row in SCENARIOS], time_step=np.arange(horizon),
              static=static_daily, switch=switching, matched_static=controls)
    a_windows = period_windows(static_daily, A_WINDOWS)
    b_diff = switching - controls
    b_widths = np.diff(np.asarray(B_WINDOWS), axis=1).ravel()
    for array in (switching, controls, b_diff):
        whole = array.mean(axis=-2)
        windows = period_windows(array, B_WINDOWS)
        np.testing.assert_allclose(np.einsum('...tm,t->...m', windows, b_widths / horizon),
                                   whole, rtol=0, atol=1e-10)
    a_results = summarize_a(output_a, a_windows, static_daily, states, a_prediction, relations)
    b_results = summary_b(output_b, switching, controls, b_prediction, responses)
    paired_rows = b_results[2]
    expected = np.average(increments[2, ..., 1:, 0] - increments[1, ..., 1:, 0],
                          axis=-1, weights=b_widths[1:])
    for target in ('retailer', 'distributor'):
        use = [j for j, scenario in enumerate(SCENARIOS) if scenario.target == target]
        for index, seed in enumerate(SEEDS):
            row, = [r for r in paired_rows if (r['group'], r['level'], r['seed'], r['method'], r['reference'],
                                              r['measure']) == ('target', target, seed, 'supply_joint',
                                                                'supply_matched', 'incremental')]
            np.testing.assert_allclose(row['cost'], expected[index, use].mean(), rtol=0, atol=1e-10)
    render(summary, static_daily, a_results, b_results)
    write_json(raw / 'export_verification.json', {'path_reconstructed_primary_seed_contrasts': len(SEEDS) * 2,
               'stage_sum_identity': True, 'weighted_time_window_identity': True})
    publish_checks(raw, summary)
