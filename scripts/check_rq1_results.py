"""Check that the published RQ1 cost tables agree across aggregation levels."""
import argparse
from itertools import product
import math
from pathlib import Path
from statistics import mean, stdev

from beer_game.evaluation.report import CONTROLS, STUDIES, read_rows
from beer_game.simulator.layout import STAGES

MODELS = (*CONTROLS, 'am')
COMBINATIONS = ('all', *map(''.join, product('BS', repeat=3)))
T_CRITICAL = {3: 4.302653, 5: 2.776445}


def require_close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f'{label}: expected {expected}, found {actual}')


def check(root):
    seed_rows = read_rows(root / 'main/seed_costs.csv')
    pair_rows = read_rows(root / 'main/paired_costs.csv')
    stage_rows = read_rows(root / 'operations/stage_metrics.csv')
    count = 0
    for study, _, split, episodes, seeds, role in STUDIES:
        rows = [row for row in seed_rows if row['study'] == study]
        costs = {(row['model'], int(row['seed']), row['combination']): float(row['cost']) for row in rows}
        expected = set(product(MODELS, seeds, COMBINATIONS))
        if len(rows) != len(expected) or costs.keys() != expected:
            raise ValueError(f'{study}: incomplete or duplicate seed/combination rows')
        if any(row['split'] != split or int(row['episodes']) != episodes for row in rows):
            raise ValueError(f'{study}: inconsistent seed-cost split or training budget')
        for model, seed in product(MODELS, seeds):
            by_combo = [costs[model, seed, combo] for combo in COMBINATIONS if combo != 'all']
            require_close(costs[model, seed, 'all'], mean(by_combo), (study, model, seed))

        pairs = [row for row in pair_rows if row['study'] == study]
        if len(pairs) != len(CONTROLS) or {row['baseline'] for row in pairs} != set(CONTROLS):
            raise ValueError(f'{study}: expected one paired comparison per control')
        for row in pairs:
            baseline = row['baseline']
            if (row['role'], row['split'], int(row['episodes']), int(row['seeds'])) != (
                role, split, episodes, len(seeds)
            ):
                raise ValueError(f'{study}: inconsistent metadata for {baseline}')
            am = [costs['am', seed, 'all'] for seed in seeds]
            control = [costs[baseline, seed, 'all'] for seed in seeds]
            differences = [a - b for a, b in zip(am, control, strict=True)]
            delta, sd = mean(differences), stdev(differences)
            margin = T_CRITICAL[len(seeds)] * sd / math.sqrt(len(seeds))
            for field, value in (
                ('am_cost', mean(am)), ('baseline_cost', mean(control)), ('mean_difference', delta),
                ('seed_sd', sd), ('ci95_low', delta - margin), ('ci95_high', delta + margin),
            ):
                require_close(float(row[field]), value, (study, baseline, field))

        for model in MODELS:
            stages = [row for row in stage_rows if row['study'] == study and row['model'] == model]
            if len(stages) != len(STAGES) or {row['stage'] for row in stages} != set(STAGES):
                raise ValueError(f'{study}: incomplete or duplicate stage rows for {model}')
            require_close(sum(float(row['cost']) for row in stages),
                          mean(costs[model, seed, 'all'] for seed in seeds), (study, model, 'stage sum'))
        count += len(rows)

    if count != len(seed_rows) or len(pair_rows) != len(STUDIES) * len(CONTROLS):
        raise ValueError('Unexpected study rows in the published cost tables')
    print(f'Verified {count} seed/combination costs, {len(pair_rows)} paired comparisons, and stage totals.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='?', type=Path, default=Path('results/rq1'))
    check(parser.parse_args().results)
