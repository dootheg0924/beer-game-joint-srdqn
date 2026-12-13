"""Render README figures from the published experiment tables."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'figures'
BASE = 'local_supply_auxiliary'
NAVY, TEAL, GRAY, GOLD = '#305887', '#00796B', '#737C90', '#BD6419'
MODELS = {
    'mixed': ('SRDQN', NAVY),
    'supply_matched': ('Matched', GRAY),
    'supply_detached': ('Detached', GOLD),
    'supply_joint': ('Joint', TEAL),
}


def rows(path):
    with (ROOT / 'results' / path).open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def panels(left, right):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for ax, title in zip(axes, [left, right]):
        ax.set_title(title, loc='left', weight='bold', pad=15, color='#172E46')
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#DFE6EC')
        ax.tick_params(length=0, pad=7, colors='#384E65')
    return fig, *axes


def performance():
    fig, cost, curve = panels('Test cost per period', 'Best validation cost so far')
    seeds = rows(f'{BASE}/final_seeds.csv')
    history = rows(f'{BASE}/validation_curve.csv')
    for x, (key, (name, color)) in enumerate(MODELS.items()):
        values = [float(r['cost']) for r in seeds if r['method'] == key]
        cost.scatter([x + (i-2)*0.055 for i in range(len(values))], values,
                     color=color, s=42, alpha=.7)
        cost.hlines(mean(values), x-.26, x+.26, color=color, lw=3)
        cost.text(x, 28.6, f'{mean(values):.2f}', color=color, ha='center',
                  weight='bold', size=13)
        by_episode = {}
        for r in history:
            if r['method'] == key:
                by_episode.setdefault(int(r['episode']), []).append(float(r['best_so_far']))
        curve.plot(sorted(by_episode), [mean(by_episode[e]) for e in sorted(by_episode)],
                   color=color, label=name, lw=2.7 if key == 'supply_joint' else 1.8)
    cost.set(xticks=range(4), xticklabels=[v[0] for v in MODELS.values()],
             ylim=(15, 30), xlabel='Dots = training seeds     Line = mean')
    curve.set_xlabel('Training episodes')
    curve.legend(frameon=False, ncol=2)
    fig.savefig(OUT / 'performance.png', dpi=180)


def operations():
    fig, stock, orders = panels('Warehouse on-hand inventory', 'Order quantity at identical states')
    windows = rows('supply_when_where/experiment_a/time_window_costs.csv')
    actions = rows('local_supply_ordering/b_conditions.csv')
    for key, marker in [('mixed', 'o'), ('supply_joint', 's')]:
        name, color = MODELS[key]
        series = [r for r in windows if r['method'] == key and r['seed'] == 'all'
                  and r['group'] == 'all' and not r['reference']
                  and int(r['stop_exclusive'])-int(r['start']) == 20]
        bins = [r for r in actions if r['panel'] == 'all' and r['condition'] == 'ip'
                and r['metric'] == key+'.order']
        style = dict(color=color, label=name, marker=marker, lw=2.5)
        stock.plot([f"{int(r['start'])+1}–{r['stop_exclusive']}" for r in series],
                   [float(r['warehouse_holding']) for r in series], **style)
        orders.plot([r['a'] for r in bins], [float(r['mean']) for r in bins], **style)
    for ax, label in [(stock, 'Period'), (orders, 'Opening inventory position')]:
        ax.set(xlabel=label, ylim=(0, 2.8))
        ax.legend(frameon=False)
    fig.savefig(OUT / 'operations.png', dpi=180)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    performance()
    operations()
