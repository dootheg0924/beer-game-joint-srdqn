"""Verify and regroup all saved original final episodes."""
from pathlib import Path

import numpy as np

from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.simulator.layout import COMBINATIONS
from .common import (COSTS, METRICS, METHODS, OP_MOMENTS, PARTNERS, SEEDS, combo_index,
                     csv_output, csv_rows, model_pairs, op_variance, read_npz, summarize)

FIELDS = (*COSTS, *OP_MOMENTS)
PUBLISHED = Path('results/local_supply_auxiliary')


def load_final(prior):
    values = np.full((len(METHODS), len(SEEDS), len(COMBINATIONS), 256, len(FIELDS)), np.nan)
    for row in csv_rows(prior / 'main_final_episodes.csv'):
        m, s = METHODS.index(row['method']), SEEDS.index(int(row['seed']))
        c, path = combo_index(row['partners']), int(row['path_id'])
        if not np.isnan(values[m, s, c, path, 0]):
            raise ValueError('Duplicate original final episode')
        values[m, s, c, path] = [float(row[k]) for k in FIELDS]
    if not np.isfinite(values).all():
        raise ValueError('Incomplete original final episode grid')
    np.testing.assert_allclose(values[..., 0], values[..., 1:5].sum(axis=-1), rtol=0, atol=1e-10)
    for m, method in enumerate(METHODS):
        for s, seed in enumerate(SEEDS):
            file = read_npz(prior / 'main' / f'{method}-s{seed}' / 'final.npz')
            np.testing.assert_array_equal(file['partners'], np.repeat(COMBINATIONS, 256))
            np.testing.assert_array_equal(file['path_id'], np.tile(np.arange(256), len(COMBINATIONS)))
            matrix = np.column_stack((file['cost'], file['stage_cost'], file['operations']))
            np.testing.assert_allclose(matrix, values[m, s].reshape(-1, len(FIELDS)), rtol=0, atol=1e-10)
    return values


def validate_published(values):
    combination = values.mean(axis=3)
    overall = op_variance(combination.mean(axis=2))
    for row in csv_rows(PUBLISHED / 'final_combinations.csv'):
        m, s, c = METHODS.index(row['method']), SEEDS.index(int(row['seed'])), combo_index(row['partners'])
        np.testing.assert_allclose(combination[m, s, c, :5], [float(row[k]) for k in COSTS], rtol=0, atol=1e-10)
    for row in csv_rows(PUBLISHED / 'final_seeds.csv'):
        m, s = METHODS.index(row['method']), SEEDS.index(int(row['seed']))
        np.testing.assert_allclose(overall[m, s], [float(row[k]) for k in METRICS], rtol=0, atol=1e-10)
    for row in csv_rows(PUBLISHED / 'final_models.csv'):
        m = METHODS.index(row['method'])
        np.testing.assert_allclose(overall[m, :, 0].mean(), float(row['mean']), rtol=0, atol=1e-10)
    for row in csv_rows(PUBLISHED / 'paired.csv'):
        m, r = [METHODS.index(row[key]) for key in ('method', 'reference')]
        np.testing.assert_allclose((overall[m, :, 0] - overall[r, :, 0]).mean(),
                                   float(row['mean_difference']), rtol=0, atol=1e-10)
    return combination, overall


def stage_rows(rows):
    """Retain stage and total cost on one row for summation checks and plotting."""
    keep = ('group', 'level', 'method', 'reference', 'priority', 'seed', 'n_seeds', 'reference_value', 'negative_seeds')
    return [{**{key: row[key] for key in keep},
             **{key: row[key] for stage in COSTS for key in
                (stage, f'{stage}_sd', f'{stage}_lo', f'{stage}_hi')}}
            for row in rows]


def run(prior, output, raw):
    values = load_final(prior)
    combination, overall = validate_published(values)
    context = {'group': 'all', 'level': 'all'}
    common = summarize(overall, METRICS, context, primary=True)
    combination_rows = list(common)
    for c, combo in enumerate(COMBINATIONS):
        combination_rows.extend(summarize(op_variance(combination[:, :, c]), METRICS,
                                          {'group': 'combination', 'level': combo}))
    factors = []
    for index, name in enumerate(PARTNERS):
        means = {}
        for policy in 'BS':
            indices = [i for i, combo in enumerate(COMBINATIONS) if combo[index] == policy]
            means[policy] = op_variance(combination[:, :, indices].mean(axis=2))
            factors.extend(summarize(means[policy], METRICS, {'group': name, 'level': policy}))
        factors.extend(summarize(means['S'] - means['B'], METRICS, {'group': name, 'level': 'S-B'},
                                 contrast_only=True, primary=name == 'distributor'))
    csv_output(output / 'combination_costs.csv', combination_rows)
    csv_output(output / 'partner_factor_effects.csv', factors)
    csv_output(output / 'stage_cost_decomposition.csv', stage_rows([*combination_rows, *factors]))

    paired = []
    for model, reference, difference, _ in model_pairs(values):
        if not reference:
            continue
        for s, c, path in np.ndindex(difference.shape[:3]):
            paired.append({'method': model, 'reference': reference, 'seed': SEEDS[s],
                           'partners': COMBINATIONS[c], 'path_id': path,
                           **dict(zip(FIELDS, difference[s, c, path], strict=True))})
    csv_output(raw / 'derived' / 'a1_path_paired.csv', paired)
    checks = {'original_episodes_csv_npz_matched': int(values[..., 0].size),
              'published_combination_rows_matched': len(csv_rows(PUBLISHED / 'final_combinations.csv')),
              'published_seed_rows_matched': len(csv_rows(PUBLISHED / 'final_seeds.csv')),
              'published_model_rows_matched': len(csv_rows(PUBLISHED / 'final_models.csv')),
              'published_contrast_rows_matched': len(csv_rows(PUBLISHED / 'paired.csv'))}
    write_json(raw / 'a1_verification.json', checks)
    return checks
