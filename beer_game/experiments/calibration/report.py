"""Export validation curves, paired costs, and reproducible checkpoint manifests."""
from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_csv, write_json
from beer_game.experiments.phase2.cases import PRIMARY, simulator_config
from beer_game.experiments.phase2.runs import checkpoint_hashes
from beer_game.experiments.phase2.scalar import BenchmarkGame
from beer_game.simulator.layout import COMBINATIONS, STAGES, WAREHOUSE

from .data import inputs
from .metrics import CONDITIONS, PRIMARY_HORIZON, evaluate
from .train import MILESTONES


LABELS = ('mixed8', *CONDITIONS)
COLORS = {'BBB': '#115B86', 'mixed': '#A84528', 'SSS': '#607E3A', 'RRR': '#675993'}
KEYS = ('physical_100', 'legacy_100', 'legacy_101')


def summarize(arrays, label):
    mask = (np.isin(arrays['partners'], COMBINATIONS) if label == 'mixed8'
            else arrays['partners'] == label)
    result = {'eval_partners': label, 'paths': int(mask.sum()),
              **{key: float(arrays[key][mask].mean()) for key in KEYS}}
    for key in ('holding_100', 'backlog_100'):
        for stage, value in zip(STAGES, arrays[key][mask].mean(axis=0), strict=True):
            result[f'{stage}_{key}'] = float(value)
    return result


def verified_npz(run, point):
    path = run / 'validation' / f'{point["episode"]:05}.npz'
    if file_hash(path) != point['validation_sha256']:
        raise ValueError(f'Validation archive changed: {path}')
    return path


def verify_frozen(lock, run, path, data, expected):
    with TemporaryDirectory() as directory:
        config = Namespace(**{**lock['simulator'], 'model_dir': directory})
        game = BenchmarkGame(config)
        brain = game.players[WAREHOUSE].brain
        try:
            brain.saver.restore(brain.session, str((run / path / 'network').resolve()))
            actual = evaluate(config, data, brain)
            with np.load(expected, allow_pickle=False) as arrays:
                for name in actual:
                    np.testing.assert_array_equal(actual[name], arrays[name], err_msg=f'{path}/{name}')
        finally:
            brain.train_writer.close()
            brain.session.close()


def plot_curves(output, curves, reference):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout='constrained')
    for case, ax in zip(PRIMARY, axes.flat, strict=True):
        for train, evaluation, style, name in (
            ('BBB', 'BBB', '-', 'BBB training on BBB'),
            ('mixed', 'BBB', '--', 'Mixed training on BBB'),
            ('mixed', 'mixed8', '-', 'Mixed training, eight combinations'),
            ('SSS', 'SSS', '-', 'SSS training on SSS'),
            ('RRR', 'RRR', ':', 'RRR training on RRR'),
        ):
            for (local_case, partner, seed), points in curves.items():
                if (local_case, partner) != (case, train):
                    continue
                episodes = [p[0]['episode'] for p in points]
                values = [p[1][evaluation]['physical_100'] for p in points]
                ax.plot(episodes, values, style, color=COLORS[train], linewidth=1.45,
                        label=f'{name} (seed {seed})')
        quantity = reference[case]['BBB']['physical_100']
        ax.axhline(quantity, color='#444444', linestyle=':', linewidth=1.1, label='All Base-stock')
        ax.set_title(case.capitalize(), loc='left', fontsize=12)
        ax.set_xlabel('Training episodes')
        ax.set_ylabel('Supply-chain cost per period')
        ax.set_yscale('log')
        ax.grid(axis='y', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    labels = {}
    for ax in axes.flat:
        handles, names = ax.get_legend_handles_labels()
        labels.update(zip(names, handles))
    fig.legend(labels.values(), labels.keys(), loc='outside upper center', ncol=2, frameon=False, fontsize=8)
    fig.savefig(output / 'learning_curves.png', dpi=155)
    plt.close(fig)


def comparison_rows(curves):
    pairs = []
    stability = []
    for (case, training, seed), points in curves.items():
        recent = [point['physical_100'] for point, _ in points[-5:]]
        prior = [point['physical_100'] for point, _ in points[-10:-5]]
        iqr = np.percentile(recent, [25, 75])
        stability.append({
            'case': case, 'training_partners': training, 'seed': seed,
            'start_episode': points[max(0, len(points) - 5)][0]['episode'],
            'end_episode': points[-1][0]['episode'], 'checkpoints': len(recent),
            'median': float(np.median(recent)), 'minimum': min(recent), 'maximum': max(recent),
            'iqr': float(iqr[1] - iqr[0]),
            'previous_window_median': float(np.median(prior)) if len(prior) == 5 else None,
        })
        mixed = curves.get((case, 'mixed', seed))
        if training == 'mixed' or mixed is None:
            continue
        specific_values = {point['episode']: data for point, data in points}
        mixed_values = {point['episode']: data for point, data in mixed}
        budgets = sorted(specific_values.keys() & mixed_values.keys())
        for budget in budgets:
            specific, shared = specific_values[budget], mixed_values[budget]
            if budget not in MILESTONES and budget != budgets[-1]:
                continue
            for label in (training, 'mixed8'):
                specific_cost = specific[label]['physical_100']
                mixed_cost = shared[label]['physical_100']
                pairs.append({
                    'case': case, 'specific_training_partners': training, 'seed': seed,
                    'budget_episodes': budget, 'eval_partners': label,
                    'specific_physical_100': specific_cost, 'mixed_physical_100': mixed_cost,
                    'mixed_minus_specific': mixed_cost - specific_cost,
                })
    return pairs, stability


def report(root, data_dir, output, *, frozen=False):
    root = root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    datasets = {}
    reference = {}
    reference_rows = []
    for case in PRIMARY:
        _, validation, manifest = inputs(case, root / 'datasets', data_dir)
        datasets[case] = (validation, manifest)
        data = evaluate(simulator_config(case), validation)
        reference[case] = {label: summarize(data, label) for label in LABELS}
        reference_rows.extend({'case': case, **row} for row in reference[case].values())
    write_csv(output / 'bs_reference.csv', reference_rows)
    curves = {}
    curve_rows, budget_rows, selected_rows = [], [], []
    shared_schedules = {}
    manifests = {'evaluation': {'primary_horizon': PRIMARY_HORIZON, 'official_horizon': 101, 'split': 'validation'},
                 'report_sha256': file_hash(Path(__file__)),
                 'datasets': {case: result[1] for case, result in datasets.items()}, 'runs': {}}
    for progress in sorted((root / 'warehouse').glob('*/*/s*/resume.json')):
        run = progress.parent
        meta = json.loads((run / 'run.json').read_text())
        lock = meta['lock']
        state = json.loads(progress.read_text())
        case, partners, seed = lock['case'], lock['partners'], lock['seed']
        validation, manifest = datasets[case]
        if lock['data'] != manifest:
            raise ValueError(f'Demand manifest changed: {run}')
        with np.load(run / 'schedule.npz', allow_pickle=False) as schedule:
            same = shared_schedules.setdefault((case, seed), schedule['path_id'])
            np.testing.assert_array_equal(same, schedule['path_id'])
        common = {'case': case, 'training_partners': partners, 'seed': seed}
        points = []
        for point in state['curve']:
            expected_updates = point['interactions'] - lock['protocol']['warmup'] + 1
            if point['updates'] != expected_updates:
                raise ValueError(f'Update budget differs: {run} at {point["episode"]}')
            with np.load(verified_npz(run, point), allow_pickle=False) as arrays:
                values = {label: summarize(arrays, label) for label in LABELS}
            points.append((point, values))
            stats = {key: value for key, value in point.items()
                     if key not in ('physical_100', 'validation_sha256')}
            curve_rows.extend({**common, **stats, **value} for value in values.values())
        curves[case, partners, seed] = points
        scope = 'mixed8' if partners == 'mixed' else partners
        best = None
        for point, values in points:
            if best is None or point['physical_100'] < best[0]['physical_100']:
                best = point, values
            if point['episode'] in MILESTONES or point['episode'] == state['episode']:
                budget_rows.append({
                    **common, 'budget_episodes': point['episode'], 'interactions': point['interactions'],
                    'seconds': point['seconds'], 'selection_scope': scope, 'last_physical_100': point['physical_100'],
                    'best_episode_to_budget': best[0]['episode'], 'best_physical_100': best[0]['physical_100'],
                    'last_bbb_physical_100': values['BBB']['physical_100'],
                    'last_sss_physical_100': values['SSS']['physical_100'],
                    'last_mixed8_physical_100': values['mixed8']['physical_100'],
                })
        if best[0]['episode'] != state['best_episode']:
            raise ValueError(f'Checkpoint selection disagrees with validation: {run}')
        checkpoints = {}
        for name, (point, values) in [('best', best), ('last', points[-1])]:
            checkpoint = state[name]
            digest = checkpoint_hashes(run / checkpoint)
            if frozen:
                verify_frozen(lock, run, checkpoint, validation, verified_npz(run, point))
            for value in values.values():
                selected_rows.append({**common, 'checkpoint': name, 'episode': point['episode'], **value})
            checkpoints[name] = {'episode': point['episode'], 'path': checkpoint, 'sha256': digest}
        manifests['runs'][str(run.relative_to(root))] = {
            'run_manifest': meta, 'checkpoints': checkpoints, 'schedule_sha256': file_hash(run / 'schedule.npz'),
            'resume_sha256': file_hash(progress), 'frozen_checkpoint_replay_verified': frozen,
        }
    if not curves:
        raise ValueError('No trained checkpoints found')
    write_csv(output / 'learning_curves.csv', curve_rows)
    write_csv(output / 'budgets.csv', budget_rows)
    write_csv(output / 'best_last.csv', selected_rows)
    pairs, stability = comparison_rows(curves)
    if pairs:
        write_csv(output / 'paired_conditions.csv', pairs)
    write_csv(output / 'stability.csv', stability)
    write_json(output / 'manifest.json', manifests)
    plot_curves(output, curves, reference)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/phase25'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/phase25'))
    parser.add_argument('--verify-frozen', action='store_true')
    args = parser.parse_args()
    report(args.root, args.data_dir, args.output, frozen=args.verify_frozen)
