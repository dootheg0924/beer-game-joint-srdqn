"""Publish the RQ1 evidence tables and comparison figure from evaluated Warehouse runs."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from beer_game.simulator.layout import STAGES

STUDIES = (
    ('early', 'legacy-analysis', 'legacy_test', 1200, (4, 5, 6), 'exploratory'),
    ('long', 'final-analysis', 'final', 5000, (4, 5, 6, 7, 8), 'primary'),
)
CONTROLS = ('mixed', 'matched')


def read_rows(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def comparison_figure(path, comparisons, stages):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    fig, (cost, operation) = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained')
    colors = {'early': '#677789', 'long': '#087C71'}
    for position, row in enumerate(reversed(comparisons)):
        delta = float(row['mean_difference'])
        error = [[delta - float(row['ci95_low'])], [float(row['ci95_high']) - delta]]
        name = {'mixed': 'Mixed', 'matched': 'Capacity control'}[row['baseline']]
        cost.errorbar(delta, position, xerr=error, fmt='o', capsize=3, color=colors[row['study']])
        cost.text(0.02, position + .22, f'{row["episodes"]:,} ep. · AM vs {name}',
                  transform=cost.get_yaxis_transform(), fontsize=9)
    cost.axvline(0, color='#182532', linewidth=.9)
    low = min(float(row['ci95_low']) for row in comparisons)
    high = max(float(row['ci95_high']) for row in comparisons)
    cost.set(ylim=(-.35, 3.65), xlim=(min(low, 0) - .7, max(high, 0) + .7), yticks=[],
             xlabel='AM minus control · cost per period', title='Paired cost by evaluation')
    cost.xaxis.set_major_locator(MultipleLocator(5))
    cost.grid(axis='x', alpha=.2)

    for offset, study in ((-.18, 'early'), (.18, 'long')):
        model_cost = {(row['model'], row['stage']): float(row['cost']) for row in stages
                      if row['study'] == study}
        deltas = [model_cost['am', stage] - model_cost['mixed', stage] for stage in STAGES]
        operation.bar([x + offset for x in range(len(STAGES))], deltas, width=.32, color=colors[study],
                      label='1,200 episodes' if study == 'early' else '5,000 episodes')
    operation.axhline(0, color='#182532', linewidth=.9)
    operation.set(xticks=range(len(STAGES)), xticklabels=[stage.title() for stage in STAGES],
                  ylabel='AM minus Mixed · cost per period', title='Where the cost difference arose')
    operation.tick_params(axis='x', labelsize=9)
    operation.legend(frameon=False, fontsize=9)
    operation.grid(axis='y', alpha=.2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def export(root, output):
    comparisons, costs, predictions, associations, stages, groups = [], [], [], [], [], []
    for study, folder, split, episodes, seeds, role in STUDIES:
        source = root / folder
        context = dict(study=study, split=split, episodes=episodes)
        rows = read_rows(source / 'seed_costs.csv')
        overall = {(row['model'], int(row['seed'])): float(row['cost'])
                   for row in rows if row['combination'] == 'all'}
        paired = {row['baseline']: row for row in read_rows(source / 'paired_summary.csv')}
        for baseline in CONTROLS:
            row = paired[baseline]
            am = mean(overall['am', seed] for seed in seeds)
            control = mean(overall[baseline, seed] for seed in seeds)
            consistent = math.isclose(am - control, float(row['mean_difference']), abs_tol=1e-12)
            if int(row['seeds']) != len(seeds) or not consistent:
                raise ValueError(f'Inconsistent paired costs in {source} for {baseline}')
            comparisons.append(dict(context, role=role, am_cost=am, baseline_cost=control, **row))
        costs.extend(dict(context, **row) for row in rows if row['model'] != 'oracle')
        predictions.extend(dict(context, **row) for row in read_rows(source / 'prediction.csv')
                           if row['seed'] == row['combination'] == 'all')
        associations.extend(dict(context, **row) for row in read_rows(source / 'error_cost_correlations.csv')
                            if row['seed'] == 'all')
        stages.extend(dict(context, **row) for row in read_rows(source / 'operations_summary.csv')
                      if row['seed'] == row['combination'] == 'all' and row['model'] != 'oracle')
        groups.extend(dict(context, **row) for row in read_rows(source / 'group_differences.csv')
                      if row['baseline'] == 'mixed')
        if study == 'early':
            oracle = [dict(context, seed=seed, mixed_cost=overall['mixed', seed], oracle_cost=overall['oracle', seed],
                           oracle_minus_mixed=overall['oracle', seed] - overall['mixed', seed])
                      for seed in seeds]
            write_rows(output / 'reference/oracle_costs.csv', oracle)

    comparisons.sort(key=lambda row: row['role'] == 'exploratory')
    for name, rows in (
        ('main/paired_costs.csv', comparisons), ('main/seed_costs.csv', costs),
        ('prediction/reconstruction.csv', predictions), ('prediction/error_cost_correlations.csv', associations),
        ('operations/stage_metrics.csv', stages), ('operations/subgroup_differences.csv', groups),
    ):
        write_rows(output / name, rows)

    validation = read_rows(root / 'long_validation.csv')
    budget = []
    for model in (*CONTROLS, 'am'):
        for episode in ('1200', '5000'):
            rows = [row for row in validation if row['model'] == model and row['episode'] == episode]
            budget.append(dict(model=model, episode=episode, seeds=len(rows),
                               raw_cost=mean(float(row['cost']) for row in rows),
                               best_so_far=mean(float(row['best_so_far']) for row in rows)))
    write_rows(output / 'learning/budget_checkpoints.csv', budget)

    sanity = json.loads((root / 'audit/sanity.json').read_text())
    fixed = [dict(case=case, stage=stage, **metrics)
             for case, results in sanity['fixed_policies'].items() for stage, metrics in results.items()]
    write_rows(output / 'reference/fixed_policy_metrics.csv', fixed)
    comparison_figure(output / 'main/paired_and_stage_costs.png', comparisons, stages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Follow-up log root with the legacy and final analyses')
    parser.add_argument('output', type=Path, help='Destination for the evidence tables and figure')
    args = parser.parse_args()
    export(args.source, args.output)
