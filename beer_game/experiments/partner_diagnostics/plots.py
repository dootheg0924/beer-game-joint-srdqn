"""Static plots for the diagnostic experiment report."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BEHAVIOR = {'base_stock': 'Base-stock', 'mixed': 'Mixed SRDQN'}
COLORS = {'B': '#17677a', 'S': '#ae5140', 'retailer': '#17677a', 'distributor': '#ae5140',
          'majority': '#6e7680', 'logistic': '#7860a5', 'forest': '#168469'}
TEXT = '#223049'


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.labelcolor': TEXT, 'axes.titlecolor': TEXT,
                         'xtick.color': TEXT, 'ytick.color': TEXT, 'axes.grid': True,
                         'grid.color': '#dae2e9', 'grid.alpha': .7, 'legend.frameon': False,
                         'figure.facecolor': 'white', 'savefig.dpi': 155})


def save(fig, output, name):
    fig.savefig(output / f'{name}.png', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def group_rows(rows, **where):
    return [row for row in rows if all(row[k] == v for k, v in where.items())]


def errorbar(ax, x, rows, key, **kwargs):
    y = np.array([row[key] for row in rows])
    low = np.array([row[f'{key}_lo'] for row in rows])
    high = np.array([row[f'{key}_hi'] for row in rows])
    ax.vlines(x, low, high, color=kwargs['color'], alpha=.65, linewidth=1)
    ax.plot(x, y, **kwargs)


def render(output, settings, decision, action, snapshots, scores, time, calibration):
    style()
    behaviors = settings['behaviors']
    targets = ('retailer', 'distributor')
    names = ('Retailer', 'Distributor')
    conditions = [(behavior, continuation) for behavior in behaviors for continuation in behaviors]
    condition_labels = [f'{BEHAVIOR[b]}\n→ {BEHAVIOR[c]}' for b, c in conditions]

    fig, axes = plt.subplots(len(behaviors), len(behaviors), figsize=(4.5 * len(behaviors), 3.2 * len(behaviors)),
                             squeeze=False, layout='constrained', sharex=True)
    for ax, (behavior, continuation) in zip(axes.flat, conditions):
        rows = sorted(group_rows(action, warehouse_behavior_policy=behavior,
                                 target='retailer', continuation=continuation), key=lambda row: row['adjustment'])
        for policy in ('B', 'S'):
            errorbar(ax, np.array([row['adjustment'] for row in rows]), rows, f'q_{policy.lower()}',
                     color=COLORS[policy], label=policy, marker='o')
        ax.set(title=f'{BEHAVIOR[behavior]} → {BEHAVIOR[continuation]}',
               xlabel='Warehouse order adjustment', ylabel='Expected remaining cost', xticks=[-2, -1, 0, 1, 2])
        ax.legend(title='Retailer')
    fig.suptitle('Expected supply-chain cost by action and Retailer policy', color=TEXT, fontsize=13)
    save(fig, output, '01_retailer_action_cost')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained', sharey=True)
    x = np.arange(len(conditions))
    for ax, target, name in zip(axes, targets, names, strict=True):
        rows = [group_rows(decision, target=target, warehouse_behavior_policy=b, continuation=c)[0]
                for b, c in conditions]
        for offset, key, label, color in [(-.10, 'point_disagreement', 'Disjoint minimizers', '#17677a'),
                                          (.10, 'confirmed_disagreement', 'MC-confirmed', '#ae5140')]:
            errorbar(ax, x + offset, rows, key, label=label, color=color, marker='o', linestyle='none')
        ax.set(title=name, xticks=x, xticklabels=condition_labels, ylim=(0, 1.03))
    axes[0].set_ylabel('Fraction of snapshots')
    axes[1].legend()
    fig.suptitle('Preferred warehouse orders under B and S', color=TEXT, fontsize=13)
    save(fig, output, '02_preferred_disagreement')

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout='constrained', squeeze=False)
    for ax, key in zip(axes, ('plugin_value', 'heldout_value'), strict=True):
        for panel, target, name in zip(ax, targets, names, strict=True):
            rows = group_rows(snapshots, target=target)
            values = [np.asarray([row[key] for row in group_rows(rows, warehouse_behavior_policy=b, continuation=c)])
                      for b, c in conditions]
            for y, (v, label) in enumerate(zip(values, condition_labels, strict=True)):
                sorted_value = np.sort(v)
                panel.step(sorted_value, np.arange(1, len(v) + 1) / len(v), where='post',
                           label=label.replace('\n', ' '), color=('#17677a', '#ae5140', '#7860a5', '#168469')[y])
            panel.axvline(0, color='#89949b', linewidth=1)
            panel.set(title=f'{name} · {"Plug-in" if key == "plugin_value" else "Held-out"}',
                      ylabel='Empirical cumulative fraction', xlabel='Remaining cost units')
    axes[0, 1].legend(fontsize=8)
    fig.suptitle('Conditional policy-information value across snapshots', color=TEXT, fontsize=13)
    save(fig, output, '03_information_value_distribution')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    for ax, key, title in zip(axes, ('mean_abs_centered_difference', 'heldout_value'),
                              ('Mean absolute centered action-cost shift', 'Held-out policy-information value'),
                              strict=True):
        for offset, target, label in zip((-.1, .1), targets, names, strict=True):
            rows = [group_rows(decision, target=target, warehouse_behavior_policy=b, continuation=c)[0]
                    for b, c in conditions]
            errorbar(ax, x + offset, rows, key, label=label, color=COLORS[target], marker='o', linestyle='none')
        ax.axhline(0, color='#89949b', linewidth=1)
        ax.set(title=title, xticks=x, xticklabels=condition_labels, ylabel='Remaining cost units')
    axes[0].legend()
    save(fig, output, '04_partner_relevance_comparison')

    fig, axes = plt.subplots(len(behaviors), 2, figsize=(9, 2.8 * len(behaviors)),
                             layout='constrained', sharey=True, squeeze=False)
    for i, behavior in enumerate(behaviors):
        for j, target in enumerate(targets):
            ax = axes[i, j]
            for model, label in [('majority', 'Majority'), ('logistic', 'Logistic'), ('forest', 'Random forest')]:
                rows = sorted(group_rows(scores, target=target, warehouse_behavior_policy=behavior, model=model),
                              key=lambda row: row['history_length'])
                ax.plot(np.arange(len(rows)), [r['roc_auc'] for r in rows], color=COLORS[model],
                        marker='o', label=label)
            ax.set(title=f'{names[j]} · {BEHAVIOR[behavior]}', ylabel='ROC-AUC', xlabel='History length',
                   xticks=np.arange(len(rows)), xticklabels=[r['history_length'] for r in rows], ylim=(.47, 1.02))
    axes[0, 1].legend()
    save(fig, output, '05_classification_by_history')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout='constrained', sharey=True)
    for ax, target, name in zip(axes, targets, names, strict=True):
        for i, behavior in enumerate(behaviors):
            rows = sorted(group_rows(time, target=target, warehouse_behavior_policy=behavior,
                                     model='forest', history_length=10), key=lambda row: row['start_period'])
            center = np.array([(r['start_period'] + r['end_period']) / 2 for r in rows])
            color = ('#17677a', '#ae5140')[i]
            ax.fill_between(center, [r['accuracy_lo'] for r in rows], [r['accuracy_hi'] for r in rows],
                            alpha=.16, color=color)
            ax.plot(center, [r['accuracy'] for r in rows], label=BEHAVIOR[behavior], color=color, marker='o')
        ax.axhline(.5, color='#89949b', linewidth=1, linestyle='--')
        ax.set(title=name, xlabel='Decision period (10-period bins)', ylabel='Accuracy', ylim=(.45, 1.02))
    axes[1].legend(loc='lower right')
    fig.suptitle('Random forest accuracy through the episode · 10-period history', color=TEXT, fontsize=13)
    save(fig, output, '06_classification_by_time')

    fig, axes = plt.subplots(len(behaviors), 2, figsize=(7, 3 * len(behaviors)), layout='constrained', squeeze=False)
    for i, behavior in enumerate(behaviors):
        for j, target in enumerate(targets):
            ax = axes[i, j]
            row, = group_rows(scores, target=target, warehouse_behavior_policy=behavior,
                              model='forest', history_length=10)
            confusion = np.array([[row['tn'], row['fp']], [row['fn'], row['tp']]])
            fraction = confusion / confusion.sum(axis=1, keepdims=True)
            ax.imshow(fraction, cmap='Blues', vmin=0, vmax=1)
            for y, x_i in np.ndindex(2, 2):
                ax.text(x_i, y, f'{confusion[y, x_i]:,}\n{fraction[y, x_i]:.1%}', va='center', ha='center',
                        color='white' if fraction[y, x_i] > .6 else TEXT)
            ax.grid(False)
            ax.set(title=f'{names[j]} · {BEHAVIOR[behavior]}', xlabel='Predicted', ylabel='True',
                   xticks=[0, 1], yticks=[0, 1], xticklabels=['S', 'B'], yticklabels=['S', 'B'])
    fig.suptitle('Random forest confusion matrices · 10-period history', color=TEXT, fontsize=13)
    save(fig, output, '07_confusion_matrix')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained', sharey=True)
    for ax, target, name in zip(axes, targets, names, strict=True):
        rows = [group_rows(decision, target=target, warehouse_behavior_policy=b, continuation=c)[0]
                for b, c in conditions]
        for offset, key, label, color in [
            (-.10, 'half_heldout_value', f'{settings["replications"] // 2} total future draws', '#ae5140'),
            (.10, 'heldout_value', f'{settings["replications"]} total future draws', '#17677a'),
        ]:
            errorbar(ax, x + offset, rows, key, label=label, color=color, marker='o', linestyle='none')
        ax.axhline(0, color='#89949b', linewidth=1)
        ax.set(title=name, ylabel='Held-out value (cost units)', xticks=x, xticklabels=condition_labels)
    axes[1].legend()
    fig.suptitle('Monte Carlo budget sensitivity with demand-path 95% intervals', color=TEXT, fontsize=13)
    save(fig, output, '08_monte_carlo_uncertainty')

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained', sharey=True)
    for ax, target, name in zip(axes, targets, names, strict=True):
        ax.plot([0, 1], [0, 1], color='#89949b', linewidth=1, linestyle='--')
        for i, behavior in enumerate(behaviors):
            rows = group_rows(calibration, target=target, warehouse_behavior_policy=behavior,
                              model='forest', history_length=10)
            p = [r['mean_probability_b'] for r in rows]
            observed = [r['observed_fraction_b'] for r in rows]
            color = ('#17677a', '#ae5140')[i]
            ax.plot(p, observed, color=color, linewidth=1, label=BEHAVIOR[behavior])
            ax.scatter(p, observed, color=color, alpha=.7, s=[12 + 175 * r['n'] / sum(
                row['n'] for row in rows) for r in rows])
        ax.set(title=name, xlabel='Mean predicted P(B)', ylabel='Observed B fraction', xlim=(0, 1), ylim=(0, 1))
    axes[0].legend()
    fig.suptitle('Random forest calibration · 10-period history', color=TEXT, fontsize=13)
    save(fig, output, '09_calibration')
