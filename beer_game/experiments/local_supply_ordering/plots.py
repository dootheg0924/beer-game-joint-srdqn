"""Publication figures for the frozen policy and action-quality comparisons."""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .analysis import AO, IP, ON_HAND, OO, SUPPLY

MODELS = ('mixed', 'supply_matched', 'supply_joint', 'supply_detached')
LABEL = dict(zip(MODELS, ('Mixed', 'Matched', 'Joint', 'Detached'), strict=True))
COLOR = dict(zip(MODELS, ('#566277', '#386cb0', '#b24931', '#367c6a'), strict=True))
PAIRS = ('supply_matched', 'mixed', 'supply_detached')


def save(fig, dest, name):
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f'{name}.png', dpi=240)
    # Stable PDF metadata makes independent exports comparable.
    fig.savefig(dest / f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def lookup(rows, **where):
    return next((row for row in rows if all(row.get(k) == v for k, v in where.items())), None)


def usable(row):
    return row is not None and row['display']


def series(ax, rows, labels, metric, color, title, *, condition='ip', b=''):
    points = [lookup(rows, metric=metric, condition=condition, a=label, b=b) for label in labels]
    x = np.arange(len(labels))
    mean = np.array([row['mean'] if usable(row) else np.nan for row in points])
    lo = np.array([row['lo'] if usable(row) else np.nan for row in points])
    hi = np.array([row['hi'] if usable(row) else np.nan for row in points])
    ax.plot(x, mean, marker='o', label=title, color=color)
    ax.fill_between(x, lo, hi, color=color, alpha=.12)
    ax.set_xticks(x, labels)


def ordering_curves(dest, rows):
    for metric, ylabel, name in (
        ('order', 'Actual order quantity', 'b01_ip_order'),
        ('adjustment', 'Order adjustment', 'b02_ip_adjustment'),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.1), layout='constrained')
        for method in MODELS:
            series(ax, rows, IP, f'{method}.{metric}', COLOR[method], LABEL[method])
        ax.set(xlabel='Opening inventory position (units)', ylabel=ylabel)
        ax.legend(ncols=2, frameon=False)
        save(fig, dest, name)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout='constrained')
    for ax, b in zip(axes.flat, AO, strict=True):
        for method in MODELS:
            series(ax, rows, IP, f'{method}.order', COLOR[method], LABEL[method], condition='ip × incoming', b=b)
        ax.set_title(f'Incoming order {b}')
        if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
            ax.text(.5, .5, 'No supported states', transform=ax.transAxes, ha='center', color='#566277')
    fig.supxlabel('Opening inventory position (units)')
    fig.supylabel('Actual order quantity')
    axes.flat[-1].legend(ncols=2, frameon=False, loc='upper right')
    save(fig, dest, 'b06_ip_order_incoming_strata')


def heatmap(dest, rows, condition, x, y, metric, xlabel, ylabel, colorbar, name):
    found = [[lookup(rows, condition=condition, a=a, b=b, metric=metric) for b in x] for a in y]
    matrix = np.array([[row['mean'] if usable(row) else np.nan for row in line] for line in found])
    valid = matrix[np.isfinite(matrix)]
    radius = np.abs(valid).max() if valid.size else 1
    radius = max(radius, .01)
    fig, ax = plt.subplots(figsize=(8.4, 5.1), layout='constrained')
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#eeeeee')
    ax.grid(False)
    image = ax.imshow(matrix, cmap=cmap, vmin=-radius, vmax=radius, aspect='auto')
    for i, line in enumerate(found):
        for j, row in enumerate(line):
            if usable(row):
                text = f'{row["mean"]:+z.2f}\n[{row["lo"]:+z.2f}, {row["hi"]:+z.2f}]\nn={row["n"]}'
                color = 'white' if abs(row['mean']) > radius * .65 else '#151515'
            else:
                text = f'n={row["n"] if row else 0}'
                color = '#666666'
            ax.text(j, i, text, ha='center', va='center', fontsize=8, color=color)
    ax.set_xticks(np.arange(len(x)), x)
    ax.set_yticks(np.arange(len(y)), y)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    fig.colorbar(image, ax=ax, shrink=.88, label=colorbar)
    save(fig, dest, name)


def disagreement(dest, rows):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True, layout='constrained')
    for ax, condition, labels, title in (
        (axes[0], 'ip', IP, 'Inventory position'), (axes[1], 'on_hand', ON_HAND, 'On-hand inventory'),
        (axes[2], 'near', SUPPLY, 'Expected near supply'),
    ):
        for measure, color, label in (('order', '#b24931', 'Actual order'), ('adjustment', '#386cb0', 'Adjustment')):
            series(ax, rows, labels, f'joint_vs_supply_matched.{measure}_disagreement', color, label,
                   condition=condition)
        ax.set(xlabel=title, ylim=(0, 1))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].set_ylabel('Joint–Matched disagreement')
    axes[-1].legend(frameon=False, loc='upper right')
    save(fig, dest, 'b05_disagreement')


def interval(ax, row, y, color):
    ax.errorbar(row['mean'], y, xerr=[[row['mean'] - row['lo']], [row['hi'] - row['mean']]],
                fmt='o', color=color, markersize=5, lw=1.5, capsize=3)


def forest(dest, rows):
    primary = [row for row in rows if row['panel'] == 'primary' and row['condition'] == 'all']
    fig, ax = plt.subplots(figsize=(7, 3.4), layout='constrained')
    for i, method in enumerate(MODELS):
        row = lookup(primary, metric=f'{method}.regret', actions='all_actions')
        interval(ax, row, i, COLOR[method])
    ax.set_yticks(np.arange(len(MODELS)), [LABEL[method] for method in MODELS])
    ax.invert_yaxis()
    ax.axvline(0, color='.55', lw=1)
    ax.set_xlabel('Held-out regret (24-period cost)')
    save(fig, dest, 'c01_heldout_regret')

    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout='constrained')
    for i, m in enumerate(PAIRS):
        for actions, dy, color in (('all_actions', -.13, '#386cb0'), ('different_order', .13, '#b24931')):
            row = lookup(primary, metric=f'joint_minus_{m}.selected_cost', actions=actions)
            interval(ax, row, i + dy, color)
    ax.set_yticks(np.arange(len(PAIRS)), [f'Joint − {LABEL[m]}' for m in PAIRS])
    ax.invert_yaxis()
    ax.axvline(0, color='.55', lw=1)
    ax.set_xlabel('Paired selected-action cost difference (24 periods)')
    ax.legend(handles=[Line2D([], [], color=color, marker='o', label=label, lw=0)
                       for color, label in (('#386cb0', 'All states'), ('#b24931', 'Different actual orders'))],
              frameon=False, loc='best')
    save(fig, dest, 'c02_paired_cost_and_disagreement')

    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout='constrained')
    sensitivity = [row for row in rows if row['panel'] == 'sensitivity' and row['condition'] == 'all']
    for i, m in enumerate(PAIRS):
        for continuation, offset in (('mixed', -.13), ('supply_joint', .13)):
            row = lookup(sensitivity, metric=f'joint_minus_{m}.selected_cost',
                         continuation=continuation, actions='all_actions')
            interval(ax, row, i + offset, COLOR[continuation])
    ax.set_yticks(np.arange(len(PAIRS)), [f'Joint − {LABEL[m]}' for m in PAIRS])
    ax.invert_yaxis()
    ax.axvline(0, color='.55', lw=1)
    ax.set_xlabel('Paired selected-action cost difference (24 periods)')
    ax.legend(handles=[Line2D([], [], color=COLOR[m], marker='o', label=f'{LABEL[m]} continuation', lw=0)
                       for m in ('mixed', 'supply_joint')], frameon=False)
    save(fig, dest, 'c06_continuation_sensitivity')


def representative(dest, records):
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout='constrained')
    x = np.array([row['order'] for row in records])
    y = np.array([row['evaluation_cost'] for row in records])
    low = np.array([row['lo'] for row in records])
    high = np.array([row['hi'] for row in records])
    ax.errorbar(x, y, yerr=[y - low, high - y], fmt='o-', color='#28394d', capsize=3)
    for row in records:
        labels = [LABEL[m] for m in row['models'].split('|') if m]
        if row['reference']:
            labels.append('MC reference')
        if labels:
            ax.annotate('\n'.join(labels), (row['order'], row['hi']), xytext=(0, 8),
                        textcoords='offset points', ha='center', va='bottom', fontsize=8)
    first = records[0]
    ax.margins(x=.14, y=.3)
    ax.set_title(f'Seed 4 · period 44 · {first["partner"]} · path {first["path_id"]}')
    ax.set(xlabel='Forced actual order quantity', ylabel='Held-out cost over 24 periods', xticks=x)
    save(fig, dest, 'c05_example_cost_curve')


def render(dest, b, c, example):
    with matplotlib.rc_context({
        'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.labelcolor': '#25303e', 'figure.facecolor': 'white',
        'axes.grid': True, 'grid.alpha': .2, 'pdf.fonttype': 42, 'savefig.facecolor': 'white',
    }):
        ordering_curves(dest, b)
        heatmap(dest, b, 'ip × near', SUPPLY, IP, 'joint_minus_supply_matched.order',
                'Expected near supply (units)', 'Opening inventory position (units)', 'Joint − Matched order',
                'b03_ip_near_supply')
        heatmap(dest, b, 'on_hand × outstanding', OO, ON_HAND, 'joint_minus_supply_matched.order',
                'Outstanding orders (units)', 'Opening on-hand (units)', 'Joint − Matched order',
                'b04_inventory_pipeline')
        disagreement(dest, b)
        forest(dest, c)
        cost = [row for row in c if row['panel'] == 'primary' and row['actions'] == 'all_actions']
        heatmap(dest, cost, 'ip × near', SUPPLY, IP, 'joint_minus_supply_matched.selected_cost',
                'Expected near supply (units)', 'Opening inventory position (units)', 'Joint − Matched cost',
                'c03_ip_near_action_cost')
        heatmap(dest, cost, 'ip × far', SUPPLY, IP, 'joint_minus_supply_matched.selected_cost',
                'Expected far supply (units)', 'Opening inventory position (units)', 'Joint − Matched cost',
                'c04_ip_far_action_cost')
        representative(dest, example)
