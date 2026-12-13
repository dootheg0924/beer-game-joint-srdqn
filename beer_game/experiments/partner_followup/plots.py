"""Scientific figures for the frozen-model follow-up."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from beer_game.experiments.partner_diagnostics.plots import errorbar, save, style

TEAL, RED, GRAY, VIOLET = '#17677a', '#ae5140', '#647380', '#7560a7'
SEED_COLORS = (TEAL, '#319474', VIOLET, '#ae5140', '#a47731')


def subset(rows, **criteria):
    return [row for row in rows if all(row[key] == value for key, value in criteria.items())]


def render(out, probe, offline, time, ranks, identify, supply):
    style()
    targets = ('retailer', 'distributor')
    seed_ids = sorted({row['seed'] for row in identify})

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), layout='constrained', sharey=True)
    for ax, target in zip(axes, targets, strict=True):
        for i, (behavior, label, color) in enumerate(
                (('base_stock', 'Base-stock', TEAL), ('mixed', 'Mixed SRDQN', RED))):
            rows = subset(probe, target=target, behavior=behavior)
            errorbar(ax, np.arange(4) + (i - .5) * .16, rows, 'roc_auc', label=label, color=color,
                     marker='o', linestyle='none')
        ax.set(title=target.title(), ylabel='Test ROC-AUC', xticks=np.arange(4),
               xticklabels=['Local\nhistory', 'Mixed\nhidden', 'AM\nembedding', 'Hidden +\nembedding'],
               ylim=(.5, 1.01))
    axes[0].legend(loc='lower right')
    fig.suptitle('Linear policy readouts of identical observation histories')
    save(fig, out, '01_probe_auc')

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), layout='constrained', sharey=True)
    for ax, target in zip(axes, targets, strict=True):
        rows = subset(offline, target=target)
        errorbar(ax, list(range(4)), rows, 'regret', color=TEAL, marker='o', linestyle='none')
        ax.axhline(0, color=GRAY, linewidth=1)
        ax.set(title=target.title(), ylabel='Cost minus factual reference',
               xticks=np.arange(4), xticklabels=['Mixed', '50:50', 'Probability', 'Factual\nreference'])
    fig.suptitle('Held-out action regret under the original partner policy')
    save(fig, out, '02_offline_regret')

    fig, ax = plt.subplots(figsize=(7.6, 4.1), layout='constrained')
    for seed, color in zip(seed_ids, SEED_COLORS):
        rows = subset(time, seed=seed, horizon='fixed_24')
        ax.plot([r['time_step'] for r in rows], [r['heldout_value'] for r in rows], label=f'Seed {seed}',
                color=color, marker='o', alpha=.65, linewidth=1)
    rows = subset(time, seed='pooled', horizon='fixed_24')
    errorbar(ax, [r['time_step'] for r in rows], rows, 'heldout_value', marker='D', color='#263548',
             label='Five-seed mean with 95% CI', linewidth=2)
    ax.set(xlabel='Decision period', ylabel='Held-out value over the next 24 periods', xticks=[12, 44, 76])
    ax.axhline(0, color=GRAY, linewidth=1)
    ax.legend(ncol=2, fontsize=8)
    save(fig, out, '03_distributor_fixed_horizon')

    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout='constrained')
    selected = subset(ranks, seed='pooled')
    for key, label, color in [('top_set_overlap', 'Overlapping preferred orders', TEAL),
                              ('pairwise_order_agreement', 'Pairwise rank agreement', RED)]:
        errorbar(ax, np.arange(len(selected)), selected, key, color=color, marker='o', label=label)
    ax.set(xlabel='Draws per independent estimate', ylabel='Agreement fraction',
           xticks=np.arange(len(selected)), xticklabels=[r['draws_per_block'] for r in selected], ylim=(.4, 1.02))
    ax.legend()
    save(fig, out, '04_distributor_ranking')

    fig, axes = plt.subplots(1, len(seed_ids), figsize=(2.2 * len(seed_ids), 3.3), layout='constrained',
                             sharey=True, squeeze=False)
    for seed, ax in zip(seed_ids, axes[0], strict=True):
        for mode, color in [('cold', TEAL), ('warm', RED)]:
            rows = [row for row in subset(identify, seed=seed, initialization=mode)
                    if (row['start'], row['stop_exclusive']) != (0, 100)]
            errorbar(ax, np.arange(4), rows, 'accuracy', marker='o', color=color, label=mode.title())
        ax.axhline(.5, color=GRAY, linestyle='--')
        ax.set(title=f'Seed {seed}', xticks=np.arange(4), xticklabels=['0–9', '10–19', '20–39', '40–99'],
               ylim=(.45, 1.02), xlabel='Period', ylabel='Accuracy' if ax is axes[0, 0] else '')
        ax.tick_params(axis='x', labelrotation=28)
    axes[0, -1].legend(loc='lower right', fontsize=8)
    fig.suptitle('Distributor identification with and without physical warm-up')
    save(fig, out, '05_distributor_warmup')

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), layout='constrained', sharey=True)
    for ax, target in zip(axes, ('received_units', 'zero_receipt_with_open_orders'), strict=True):
        for model, label, color in [('train_mean', 'Training mean', GRAY), ('current_row', 'Current row', RED),
                                    ('history_10', '10-period history', TEAL)]:
            rows = subset(supply, behavior='mixed', target=target, model=model)
            ax.plot(np.arange(len(rows)), [r['r2'] for r in rows], color=color, label=label, marker='o')
        ax.set(title={'received_units': 'Cumulative receipts', 'zero_receipt_with_open_orders':
                      'Zero-receipt periods with open orders'}[target],
               xlabel='Future period offsets', ylabel='Test R²',
               xticks=np.arange(len(rows)), xticklabels=[f'{r["start_offset"]}–{r["end_offset"]}' for r in rows])
        ax.axhline(0, color=GRAY, linewidth=1, alpha=.5)
    axes[0].legend()
    save(fig, out, '06_local_supply_targets')
