"""Figures for static heterogeneity, policy switching and supply forecasts."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from beer_game.experiments.partner_diagnostics.plots import errorbar, save, style
from beer_game.simulator.layout import COMBINATIONS, STAGES

from .common import METHODS, csv_rows
from .operations import BACKLOG, HOLD

COLORS = ('#17677a', '#956837', '#72559a', '#aa4a50')
NAMES = dict(zip(METHODS, ('Mixed', 'Matched', 'Joint', 'Detached'), strict=True))


def rows_matching(rows, **where):
    return [row for row in rows if all(row[k] == v for k, v in where.items())]


def rows_numeric(rows):
    converted = []
    for row in rows:
        converted.append({key: float(value) if key.startswith('cost') and value else value
                          for key, value in row.items()})
    return converted


def paired_markers(ax, x, rows, metric, color, label):
    errorbar(ax, x, rows, metric, color=color, label=label, marker='o', linestyle='none')


def static_figures(summary, out, daily, forecast):
    original = summary / 'experiment_a'
    combos = rows_numeric(csv_rows(original / 'combination_costs.csv'))
    factors = rows_numeric(csv_rows(original / 'partner_factor_effects.csv'))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained', sharey=True)
    x = np.arange(len(COMBINATIONS))
    for ax, reference, color in zip(axes, ('supply_matched', 'mixed'), COLORS[:2], strict=True):
        data = rows_matching(combos, group='combination', seed='all', method='supply_joint', reference=reference)
        paired_markers(ax, x, data, 'cost', color, f'Joint − {NAMES[reference]}')
        ax.axhline(0, color='#8c959e', linewidth=1)
        ax.set(title=f'Joint − {NAMES[reference]}', xticks=x, xticklabels=COMBINATIONS,
               xlabel='Original static partner combination', ylabel='Cost difference per period')
    save(fig, out, 'a01_partner_combinations')

    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout='constrained')
    x = np.arange(3)
    for offset, reference, color in ((-.08, 'supply_matched', COLORS[0]), (.08, 'mixed', COLORS[1])):
        data = rows_matching(factors, group='distributor', seed='all', method='supply_joint', reference=reference)
        paired_markers(ax, x + offset, data, 'cost', color, f'Joint − {NAMES[reference]}')
    ax.axhline(0, color='#8c959e', linewidth=1)
    ax.set(xticks=x, xticklabels=['Distributor B', 'Distributor S', 'S − B interaction'],
           ylabel='Cost difference per period')
    ax.legend()
    save(fig, out, 'a02_distributor_factor')

    fig, ax = plt.subplots(figsize=(8, 3.7), layout='constrained')
    x = np.arange(len(STAGES))
    for offset, reference, color in ((-.08, 'supply_matched', COLORS[0]), (.08, 'mixed', COLORS[1])):
        row, = rows_matching(combos, group='all', seed='all', method='supply_joint', reference=reference)
        values = [{k: float(row[f'{stage}{suffix}']) for k, suffix in
                   (('difference', ''), ('difference_lo', '_lo'), ('difference_hi', '_hi'))} for stage in STAGES]
        paired_markers(ax, x + offset, values, 'difference', color, f'Joint − {NAMES[reference]}')
    ax.axhline(0, color='#8c959e', linewidth=1)
    ax.set(xticks=x, xticklabels=[s.title() for s in STAGES], ylabel='Stage cost difference per period')
    ax.legend()
    save(fig, out, 'a03_stage_decomposition')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained', sharex=True)
    for ax, metric, title in zip(axes, (HOLD, BACKLOG), ('Warehouse holding', 'Warehouse backlog'), strict=True):
        for j, (method, color) in enumerate(zip(METHODS, COLORS, strict=True)):
            ax.plot(daily[j, ..., metric].mean(axis=(0, 1)), label=NAMES[method], color=color)
        ax.set(title=title, xlabel='Period', ylabel='Units at period end')
    axes[1].legend()
    save(fig, out, 'a04_warehouse_inventory')

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), layout='constrained', sharey=True)
    for ax, head in zip(axes, ('near', 'far'), strict=True):
        for method, color in zip(METHODS[2:], COLORS[2:], strict=True):
            rows = rows_matching(forecast, seed='all', group='origin_window', head=head, method=method)
            ax.plot(np.arange(len(rows)), [r['rmse'] for r in rows], color=color, marker='o', label=NAMES[method])
        ax.set(title=head.title(), ylabel='Receipt forecast RMSE', xlabel='Prediction origin window',
               xticks=np.arange(len(rows)), xticklabels=[r['level'] for r in rows])
    axes[0].legend()
    save(fig, out, 'a05_static_prediction')


def switching_figures(out, paired, period, forecasts):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained', sharex=True)
    x = np.arange(2)
    for ax, measure, title in zip(axes, ('switch', 'incremental'), ('Absolute switch costs', 'Switch − static costs'),
                                  strict=True):
        for offset, reference, color in ((-.09, 'supply_matched', COLORS[0]), (.09, 'mixed', COLORS[1])):
            rows = rows_matching(paired, seed='all', group='target', method='supply_joint',
                                 reference=reference, measure=measure)
            paired_markers(ax, x + offset, rows, 'cost', color, f'Joint − {NAMES[reference]}')
        ax.axhline(0, color='#8c959e', linewidth=1)
        ax.set(title=title, ylabel='Paired difference per post-switch period',
               xticks=x, xticklabels=['Retailer', 'Distributor'])
    axes[0].legend()
    save(fig, out, 'b01_absolute_and_incremental')

    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), layout='constrained', sharex=True)
    for i, target in enumerate(('retailer', 'distributor')):
        for ax, metric, title in zip(axes[i], ('cost', 'mean_order', 'mean_receipt'),
                                     ('Cost', 'Warehouse order', 'Warehouse receipt'), strict=True):
            for method, color in zip(METHODS, COLORS, strict=True):
                rows = rows_matching(period, group='target', level=target, method=method, reference='')
                ax.plot([row['time_step'] for row in rows], [row[metric] for row in rows],
                        label=NAMES[method], color=color)
            ax.axvline(50, linewidth=1, linestyle='--', color='#8c959e')
            ax.axhline(0, linewidth=.8, color='#8c959e')
            ax.set(title=f'{target.title()} · {title}', xlabel='Period' if i else '',
                   ylabel='Switch − static')
    axes[0, 2].legend(fontsize=8)
    save(fig, out, 'b02_switching_dynamics')

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), layout='constrained', sharey=True)
    selected = rows_matching(paired, group='scenario', seed='all', method='supply_joint',
                             reference='supply_matched', measure='incremental')
    for i, target in enumerate(('retailer', 'distributor')):
        ax = axes[i]
        rows = selected[i * 8:(i + 1) * 8]
        x = np.arange(len(rows))
        paired_markers(ax, x, rows, 'cost', COLORS[i], 'Joint − Matched')
        ax.axhline(0, color='#8c959e', linewidth=1)
        ax.set(title=target.title(), xticks=x, xticklabels=[row['level'] for row in rows],
               ylabel='Incremental cost difference per period')
        ax.tick_params(axis='x', labelrotation=40)
    save(fig, out, 'b03_switching_scenarios')

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout='constrained', sharey=True)
    for ax, head in zip(axes, ('near', 'far'), strict=True):
        for method, color in zip(METHODS[2:], COLORS[2:], strict=True):
            for evaluation, line in (('switch', '-'), ('static', '--')):
                rows = rows_matching(forecasts, seed='all', group='all', kind='target_window',
                                     method=method, head=head, evaluation=evaluation)
                ax.plot(np.arange(len(rows)), [r['rmse'] for r in rows], color=color, marker='o',
                        linestyle=line, label=f'{NAMES[method]} {evaluation}')
        ax.set(title=head.title(), ylabel='Receipt forecast RMSE', xticks=np.arange(4),
               xticklabels=['Pre only', 'Crossing', 'Post target\nPre origin', 'Post origin'])
    axes[0].legend(fontsize=8)
    save(fig, out, 'b04_switching_prediction')


def render(summary, static_daily, a, b):
    style()
    out = summary / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    static_figures(summary, out, static_daily, a[2])
    switching_figures(out, b[2], b[3], b[4])
