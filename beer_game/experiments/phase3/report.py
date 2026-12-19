"""Summaries of locked validation trajectories, screening and capacity effects."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from beer_game.experiments.calibration.data import inputs
from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_csv, write_json
from beer_game.experiments.phase2.cases import simulator_config
from beer_game.simulator.layout import COMBINATIONS, STAGES

from .evaluate import validation
from .frozen import read, restore
from .targets import PHASE_A, PHASE_B, variant


OPERATIONS = ('warehouse_inventory', 'warehouse_backlog', 'warehouse_order',
              'warehouse_within_episode_order_variance', 'warehouse_receipts')


def sources(root, profile='full'):
    for summary in sorted((root / profile).glob('*/*/s*/summary.json')):
        run = summary.parent
        case, label, seed = run.parts[-3:]
        yield case, label, int(seed[1:]), run, read(summary), False
    if profile == 'full':
        for location in sorted((root / 'reuse').glob('*/mixed-s4.json')):
            reused = read(location)
            run = Path(reused['directory'])
            for tag, file in (('run_sha256', 'run.json'), ('summary_sha256', 'summary.json'),
                              ('schedule_sha256', 'schedule.npz')):
                if file_hash(run / file) != reused[tag]:
                    raise ValueError(f'Phase 2.5 control changed after verification: {run / file}')
            saved = read(run / 'summary.json')
            yield location.parent.name, 'mixed', 4, run, {
                **saved, 'episode': saved['current_episode'],
                'checkpoint_sha256': {k: v['sha256'] for k, v in saved['checkpoint'].items()},
            }, True


def arrays_at(directory, point):
    path = directory / 'validation' / f'{point["episode"]:05}.npz'
    if file_hash(path) != point['validation_sha256']:
        raise ValueError(f'Modified validation data: {path}')
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def summarize(arrays, group):
    labels = arrays['partners']
    mask = (labels != 'RRR') if group == 'B/S average' else (labels == group)
    result = {'partners': group, 'episodes_evaluated': int(mask.sum())}
    for key in ('physical_100', 'legacy_100', 'legacy_101'):
        result[key] = float(arrays[key][mask].mean())
    for key in ('holding_100', 'backlog_100'):
        result.update({f'{stage}_{key}': float(value) for stage, value in
                       zip(STAGES, arrays[key][mask].mean(axis=0), strict=True)})
    for i, name in enumerate(OPERATIONS):
        result[name] = float(arrays['operations'][mask, i].mean()) if 'operations' in arrays else None
    errors = sorted(key for key in arrays if key.startswith('nrmse_'))
    result['average_own_target_nrmse'] = float(np.mean([arrays[key][mask].mean() for key in errors])) if errors else None
    return result


def learning_stats(points, reference):
    cost = np.asarray([p['physical_100'] for p in points])
    episodes = np.asarray([p['episode'] for p in points])
    last = cost[-5:]
    threshold = np.flatnonzero(cost <= reference)
    spikes = np.asarray([max(0., cost[i] - np.median(cost[i - 3:i]))
                         if cost[i] > 1.5 * np.median(cost[i - 3:i]) else 0. for i in range(3, len(cost))])
    best = np.minimum.accumulate(cost)

    def auc(values):
        return float(np.trapz(values, episodes) / (episodes[-1] - episodes[0])) if len(values) > 1 else float(values[0])

    return {
        'cost_at_1000': next((float(v) for n, v in zip(episodes, cost, strict=True) if n == 1000), None),
        'first_reference_episode': int(episodes[threshold[0]]) if len(threshold) else None,
        'curve_mean_auc': auc(cost), 'best_so_far_auc': auc(best),
        'tail_median': float(np.median(last)), 'tail_iqr': float(np.diff(np.percentile(last, [25, 75]))[0]),
        'tail_min': float(last.min()), 'tail_max': float(last.max()),
        'spikes': int(np.count_nonzero(spikes)), 'largest_spike': float(spikes.max(initial=0.)),
    }


def curve_figure(output, curves, reference, *, case='basic'):
    options = (PHASE_A if case == 'basic' else
               tuple(sorted({name for env, name, _ in curves if env == case})))
    colors = dict(zip(options, plt.get_cmap('tab10').colors))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    for seed, ax in zip((4, 5), axes, strict=True):
        for label in options:
            points = curves.get((case, label, seed))
            if points:
                ax.plot([p['episode'] for p in points], [p['physical_100'] for p in points],
                        color=colors[label], label=label.replace('-z16', ''), linewidth=1.2)
        ax.axhline(reference[case], linestyle=':', color='#333333', linewidth=1, label='BS focal')
        ax.set_title(f'{case.capitalize()}, seed {seed}', loc='left')
        ax.set_xlabel('Training episodes')
        ax.set_ylabel('Physical cost per period')
        ax.set_yscale('log')
        ax.grid(alpha=.25, axis='y')
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = {}, []
    for ax in axes:
        elements, names = ax.get_legend_handles_labels()
        for element, name in zip(elements, names, strict=True):
            handles[name] = element
    labels = list(handles)
    fig.legend([handles[key] for key in labels], labels, loc='outside upper center', ncol=6, fontsize=8, frameon=False)
    filename = 'target_learning_curves.png' if case == 'basic' else 'normal_learning_curves.png'
    fig.savefig(output / filename, dpi=155)
    plt.close(fig)


def capacity_report(rows, output):
    table = {(v['model'], v['seed']): v for v in rows if v['case'] == 'basic'}
    names = ('total', 'nearfar', 'step8')
    sizes = (4, 8, 16, 32)
    values = []
    for seed in (4, 5):
        for name in names:
            for z in sizes:
                joint, matched = table.get((f'joint-{name}-z{z}', seed)), table.get((f'matched-z{z}', seed))
                present = joint is not None and matched is not None and joint['episodes'] == matched['episodes']
                values.append({
                    'seed': seed, 'target': name, 'latent': z,
                    'episodes': joint['episodes'] if joint else None,
                    'matched_episodes': matched['episodes'] if matched else None,
                    'joint_best': joint['best'] if joint else None, 'matched_best': matched['best'] if matched else None,
                    'matched_minus_joint': matched['best'] - joint['best'] if present else None,
                    'joint_last': joint['last'] if joint else None,
                    'joint_own_target_nrmse': joint['average_own_target_nrmse'] if joint else None,
                    'joint_tail_iqr': joint['tail_iqr'] if joint else None,
                    'joint_inference_parameters': joint['inference_parameters'] if joint else None,
                    'matched_inference_parameters': matched['inference_parameters'] if matched else None,
                })
    write_csv(output / 'capacity.csv', values)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout='constrained')
    selection = [r for r in values if r['seed'] == 4]
    for key, title, cmap, ax in (
        ('joint_best', 'Validation-best physical cost', 'viridis_r', axes[0]),
        ('matched_minus_joint', 'Matched minus Joint', 'RdBu', axes[1]),
    ):
        scores = np.array([r[key] if r[key] is not None and r['episodes'] == 5000 else np.nan for r in selection])
        m = scores.reshape(len(names), len(sizes))
        image = ax.imshow(m, cmap=cmap)
        ax.set_xticks(range(len(sizes)), labels=sizes)
        ax.set_yticks(range(len(names)), labels=names)
        ax.set_xlabel('Latent dimension')
        ax.set_title(title)
        for i, j in np.ndindex(m.shape):
            ax.text(j, i, f'{m[i, j]:.2f}' if np.isfinite(m[i, j]) else '—', ha='center', va='center',
                    color='#111111', backgroundcolor='white', fontsize=9)
        fig.colorbar(image, ax=ax, shrink=.78)
    fig.suptitle('Basic, seed 4, 5,000 episodes')
    fig.savefig(output / 'capacity_heatmap.png', dpi=155)
    plt.close(fig)



def markdown_summary(rows, destination):
    groups = {}
    for row in rows:
        groups.setdefault((row['case'], row['model'], row['episodes']), []).append(row)
    lines = [
        '# Phase 3 validation summaries', '',
        'Costs are the physical supply-chain cost per period on the Phase 2.5 validation panel.', '',
        '| Case | Model | Episodes | Seeds | Mean best | Mean last | Mean raw-curve AUC | Mean tail median |',
        '| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |',
    ]
    for (case, model, episodes), group in sorted(groups.items()):
        seeds = ', '.join(str(row['seed']) for row in sorted(group, key=lambda v: v['seed']))
        best, last, auc, tail = (np.mean([r[key] for r in group])
                                 for key in ('best', 'last', 'curve_mean_auc', 'tail_median'))
        lines.append(f'| {case} | {model} | {episodes} | {seeds} | {best:.3f} | {last:.3f} | {auc:.3f} | {tail:.3f} |')
    lines.extend(['', 'The seed is the independent learning replicate. These are descriptive validation statistics.', ''])
    destination.write_text('\n'.join(lines), encoding='utf-8')


def report(root, data_dir, output, *, frozen=False):
    output.mkdir(parents=True, exist_ok=True)
    policy_rows, run_rows, curve_rows, references = [], [], [], {}
    archived, curves, schedules = {}, {}, {}
    for case in ('basic', 'normal'):
        _, demand, manifest = inputs(case, root / 'datasets', data_dir)
        arrays = validation(simulator_config(case), demand, None)
        archived[case] = (demand, manifest, arrays)
        references[case] = summarize(arrays, 'B/S average')['physical_100']
        policy_rows.extend({
            'case': case, 'model': 'bs_focal', 'seed': None,
            'checkpoint': 'reference', 'episode': 0, **summarize(arrays, group),
        } for group in ('B/S average', *COMBINATIONS, 'RRR'))
    for case, label, seed, run, summary, reused in sources(root):
        lock = read(run / 'run.json')['lock']
        state = read(run / 'resume.json')
        demand, manifest, _ = archived[case]
        if lock['data'] != manifest:
            raise ValueError(f'Training data changed: {run}')
        identity = file_hash(run / 'schedule.npz')
        if identity != schedules.setdefault((case, seed), identity):
            with np.load(run / 'schedule.npz', allow_pickle=False) as archive:
                with np.load(schedules[(case, seed, 'path')], allow_pickle=False) as expected:
                    for key in expected.files:
                        np.testing.assert_array_equal(archive[key], expected[key])
        schedules.setdefault((case, seed, 'path'), run / 'schedule.npz')
        common = {'case': case, 'model': label, 'seed': seed}
        points = [row for row in state['curve'] if row['episode'] <= summary['episode']]
        cost = min(points, key=lambda p: p['physical_100'])
        if summary['best_episode'] != cost['episode']:
            raise ValueError(f'Selection checkpoint differs: {run}')
        curves[case, label, seed] = points
        checkpoint_rows = {}
        for choice, point in [('best', cost), ('last', points[-1])]:
            arrays = arrays_at(run, point)
            if frozen or reused:
                with restore(run, name=label, checkpoint=choice) as (config, brain):
                    reproduced = validation(config, demand, brain)
                for field in arrays:
                    np.testing.assert_array_equal(arrays[field], reproduced[field], err_msg=f'{case}/{label}/{choice}')
                arrays = reproduced
            checkpoint_rows[choice] = summarize(arrays, 'B/S average')
            policy_rows.extend({**common, 'checkpoint': choice, 'episode': point['episode'],
                                **summarize(arrays, group)} for group in ('B/S average', *COMBINATIONS, 'RRR'))
        best, last = checkpoint_rows['best'], checkpoint_rows['last']
        spec = variant(label)
        run_rows.append({
            **common, 'episodes': summary['episode'], 'interactions': points[-1]['interactions'],
            'best_episode': cost['episode'], 'best': best['physical_100'], 'last': last['physical_100'],
            'best_last_gap': last['physical_100'] - best['physical_100'],
            'best_legacy100': best['legacy_100'], 'best_legacy101': best['legacy_101'],
            'average_own_target_nrmse': best['average_own_target_nrmse'],
            'inference_parameters': summary.get('inference_parameters', 41011 if case == 'basic' else 41383),
            'online_trainable_parameters': summary.get('online_trainable_parameters', 41011 if case == 'basic' else 41383),
            'latent': spec.latent, 'target': spec.target, 'reused': reused,
            **learning_stats(points, references[case]),
        })
        for point in points:
            curve_rows.append({
                **common, 'episode': point['episode'], 'interactions': point['interactions'],
                'physical_100': point['physical_100'], 'seconds': point['seconds'], 'epsilon': point['epsilon'],
                'td_loss': point.get('mean_td_loss'), 'aux_loss': point.get('mean_aux_loss'),
            })
    if not run_rows:
        raise ValueError('No completed Phase 3 runs')
    fits = {(r['case'], r['model'], r['seed'], r['episodes']): r['best'] for r in run_rows}
    for row in run_rows:
        a = row['case'], row['seed'], row['episodes']
        mixed = fits.get((a[0], 'mixed', *a[1:]))
        matched = fits.get((a[0], f'matched-z{row["latent"]}', *a[1:]))
        row['improvement_vs_bs_percent'] = 100. * (1. - row['best'] / references[row['case']])
        row['improvement_vs_mixed_percent'] = 100. * (1. - row['best'] / mixed) if mixed else None
        row['improvement_vs_matched_percent'] = 100. * (1. - row['best'] / matched) if matched else None
    write_csv(output / 'runs.csv', run_rows)
    markdown_summary(run_rows, output / 'validation_summary.md')
    write_csv(output / 'learning_curves.csv', curve_rows)
    write_csv(output / 'policy_and_operations.csv', policy_rows)
    curve_figure(output, curves, references)
    capacity_report(run_rows, output)
    write_json(output / 'run_manifest.json', {
        'frozen_replay_checked': frozen,
        'runs': [
            {'case': case, 'model': label, 'seed': seed, 'directory': str(run), 'reused': reused,
             'metadata_sha256': file_hash(run / 'run.json'), 'summary_sha256': file_hash(run / 'summary.json'),
             'summary': summary}
            for case, label, seed, run, summary, reused in sources(root)
        ],
        'phase_a_model_inventory': PHASE_A, 'phase_b_new_model_inventory': PHASE_B,
    })
    return run_rows


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/phase3'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/phase3'))
    parser.add_argument('--verify-frozen', action='store_true')
    args = parser.parse_args()
    report(args.root, args.data_dir, args.output, frozen=args.verify_frozen)
