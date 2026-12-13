"""Static figures for the training and frozen evaluation."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from beer_game.experiments.partner_diagnostics.plots import save, style
from beer_game.simulator.layout import STAGES

NAMES = {'mixed': 'Mixed', 'supply_matched': 'Matched', 'supply_joint': 'Joint', 'supply_detached': 'Detached'}
COLORS = ('#17677a', '#8c6335', '#72559a', '#a34447')


def plots(out, curves, seeds, paired, models, forecast, diagnostics):
    style()
    if curves:
        for metric, label in [('raw_cost', 'Raw validation cost'), ('best_so_far', 'Best-so-far validation cost')]:
            fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), layout='constrained', sharey=True)
            for ax, field in zip(axes, ('environment_steps', 'td_updates'), strict=True):
                for (method, name), color in zip(NAMES.items(), COLORS, strict=True):
                    by_episode = {}
                    for row in curves:
                        if row['method'] == method:
                            by_episode.setdefault(row[field], []).append(row[metric])
                    x = sorted(by_episode)
                    y = [np.mean(by_episode[i]) for i in x]
                    ax.plot(x, y, color=color, label=name)
                ax.set(xlabel=field.replace('_', ' ').capitalize(), ylabel=label)
            axes[1].legend()
            save(fig, out, f'validation_{metric}')
    if seeds:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), layout='constrained')
        for (method, name), color in zip(NAMES.items(), COLORS, strict=True):
            rows = [row for row in seeds if row['method'] == method]
            axes[0].plot([r['seed'] for r in rows], [r['cost'] for r in rows], color=color, label=name, marker='o')
        for key in dict.fromkeys((row['method'], row['reference']) for row in paired):
            rows = [row for row in paired if (row['method'], row['reference']) == key]
            axes[1].plot([r['seed'] for r in rows], [r['difference'] for r in rows],
                         label=' − '.join(NAMES[m] for m in key), marker='o')
        axes[0].set(xlabel='Training seed', ylabel='Final cost per period')
        axes[1].set(xlabel='Training seed', ylabel='Paired difference per period')
        axes[1].axhline(0, color='#849199', linewidth=1)
        for ax in axes:
            ax.legend(fontsize=8)
        save(fig, out, 'final_seed_costs')
        fig, ax = plt.subplots(figsize=(7, 3.4), layout='constrained')
        previous = np.zeros(len(models))
        for stage in STAGES:
            values = np.array([row[stage] for row in models])
            ax.bar([NAMES[row['method']] for row in models], values, bottom=previous, label=stage.title())
            previous += values
        ax.set_ylabel('Mean final cost per period')
        ax.legend(ncols=2)
        save(fig, out, 'stage_costs')
    if forecast:
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout='constrained')
        for ax, head in zip(axes, ('near', 'far'), strict=True):
            for method, color in zip(('supply_joint', 'supply_detached'), COLORS[2:], strict=True):
                rows = [r for r in forecast if r['method'] == method and r['head'] == head]
                ax.plot([r['seed'] for r in rows], [r['rmse'] for r in rows], color=color,
                        marker='o', label=NAMES[method])
            ax.set(title=head.title(), xlabel='Training seed', ylabel='Receipt forecast RMSE')
        axes[1].legend()
        save(fig, out, 'supply_prediction')
    if diagnostics:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout='constrained')
        for ax, metric, title in zip(axes, ('td_loss', 'aux_loss', 'near_valid_ratio'),
                                     ('TD loss', 'Masked auxiliary loss', 'Valid auxiliary fraction'), strict=True):
            for (method, name), color in zip(NAMES.items(), COLORS, strict=True):
                by_episode = {}
                for row in diagnostics:
                    if row['method'] == method and row[metric] != '':
                        by_episode.setdefault(row['interactions'], []).append(row[metric])
                x = sorted(by_episode)
                if x:
                    ax.plot(x, [np.mean(by_episode[i]) for i in x], color=color, label=name)
                if metric == 'near_valid_ratio' and x:
                    far = [np.mean([row['far_valid_ratio'] for row in diagnostics
                                   if row['method'] == method and row['interactions'] == i]) for i in x]
                    ax.plot(x, far, color=color, linestyle='--')
            ax.set(title=title, xlabel='Environment steps')
        axes[0].legend(fontsize=8)
        axes[-1].set_title('Valid ratio · near solid / far dashed')
        save(fig, out, 'training_diagnostics')
