"""Manage the four-method local supply prediction campaign."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

PILOT_WEIGHTS = (.001, .01, .1, 1.)
PILOT_SEEDS = (104, 105)
TRAIN_SEEDS = (4, 5, 6, 7, 8)
METHODS = ('mixed', 'supply_matched', 'supply_joint', 'supply_detached')


def cases(phase, weight=None):
    if phase == 'pilot':
        return [(f'{method}-s{seed}-l{candidate:g}', method, seed, candidate, 2500)
                for candidate in PILOT_WEIGHTS for seed in PILOT_SEEDS for method in METHODS[2:]]
    if phase == 'smoke':
        return [(f'{method}-s4', method, 4, .01 if method in METHODS[2:] else 0., 4) for method in METHODS]
    return [(f'{method}-s{seed}', method, seed, weight if method in METHODS[2:] else 0., 5000)
            for seed in TRAIN_SEEDS for method in METHODS]


def configure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'smoke', 'pilot', 'select', 'main', 'final',
                                          'run', 'export', 'status'))
    parser.add_argument('--root', type=Path, default=Path('logs/local_supply_auxiliary'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--summary', type=Path, default=Path('results/local_supply_auxiliary'))
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--stage', choices=('smoke', 'pilot', 'main'), default='main')
    parser.add_argument('--case')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    if args.jobs < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error('Job count and stop episode must be positive')
    return args


def one_case(args, phase, case_id):
    from .train import COMMON, SMOKE, settings, train

    lock = args.root / 'selection.json'
    weight = None
    if phase == 'main':
        if not lock.is_file():
            raise ValueError('Run the locked pilot selection before main training')
        from .train import code_hashes
        choice = json.loads(lock.read_text())
        if choice['source_sha256'] != code_hashes():
            raise ValueError('Main training code differs from the selected pilot')
        weight = choice['lambda']
    matching = [case for case in cases(phase, weight) if case[0] == case_id]
    if len(matching) != 1:
        raise ValueError(f'Unknown case in {phase}: {case_id}')
    name, method, seed, weight, budget = matching[0]
    return train(args.root / phase / name, settings(method, seed, weight, budget,
                 SMOKE if phase == 'smoke' else COMMON), args.root / 'splits', args.data, args.stop_after)


def parallel(args, phase, entries):
    root = args.root / phase
    root.mkdir(parents=True, exist_ok=True)
    def launch(case):
        name = case[0]
        if (root / name / 'summary.json').exists():
            return name, 0
        command = [sys.executable, '-m', __spec__.name, 'run', '--stage', phase, '--root', str(args.root),
                   '--data', str(args.data), '--case', name]
        with (root / f'{name}.log').open('a') as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        print(f'{phase} {name} returncode={process.returncode}', flush=True)
        return name, process.returncode

    with ThreadPoolExecutor(max_workers=args.jobs) as jobs:
        statuses = list(jobs.map(launch, entries))
    failures = [name for name, status in statuses if status]
    if failures:
        raise SystemExit(f'{phase} incomplete: {", ".join(failures)}')


def selection(args):
    from .train import COMMON, code_hashes
    from beer_game.experiments.demand import file_hash
    from beer_game.experiments.partner_diagnostics.data import write_json

    rows = []
    sources = code_hashes()
    manifest_sha = file_hash(args.root / 'splits' / 'manifest.json')
    for name, method, seed, weight, budget in cases('pilot'):
        directory = args.root / 'pilot' / name
        run = json.loads((directory / 'summary.json').read_text())
        meta = json.loads((directory / 'config.json').read_text())['lock']
        validation = sorted((directory / 'validation').glob('*.npz'))
        expected = sorted({*range(COMMON['validate_every'], budget + 1, COMMON['validate_every']), budget})
        if (run['episode'] != budget or run['updates'] != budget * COMMON['horizon'] - COMMON['warmup'] + 1
                or meta['source_sha256'] != sources or meta['split_sha256'] != manifest_sha
                or [int(p.stem) for p in validation] != expected):
            raise ValueError(f'Pilot run incomplete or incompatible: {name}')
        rows.append({'method': method, 'seed': seed, 'lambda': weight, 'best_episode': run['best_episode'],
                     'validation_cost': run['validation_cost'], 'summary_sha256': file_hash(directory / 'summary.json')})
    scores = {str(w): sum(r['validation_cost'] for r in rows if r['lambda'] == w) / 4 for w in PILOT_WEIGHTS}
    winner = min(PILOT_WEIGHTS, key=lambda w: (scores[str(w)], w))
    record = {'lambda': winner, 'candidates': scores, 'pilot': rows, 'source_sha256': sources,
              'split_sha256': manifest_sha, 'rule': 'minimum mean validation-best cost of two methods and two seeds'}
    path = args.root / 'selection.json'
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError('Pilot selection has already been locked with different inputs')
    write_json(path, record)
    print(json.dumps(scores), f'selected={winner}', flush=True)
    return winner


def main():
    args = configure()
    for key, value in {'CUDA_VISIBLE_DEVICES': '-1', 'TF_ENABLE_ONEDNN_OPTS': '1', 'TF_NUM_INTEROP_THREADS': '1',
                       'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '3'}.items():
        os.environ.setdefault(key, value)
    phase = args.phase
    if phase == 'prepare':
        from .data import create_splits
        create_splits(args.data, args.root / 'splits')
    elif phase == 'run':
        one_case(args, args.stage, args.case)
    elif phase == 'pilot':
        parallel(args, phase, cases(phase))
    elif phase == 'select':
        selection(args)
    elif phase == 'main':
        weight = selection(args)
        parallel(args, phase, cases(phase, weight))
    elif phase in ('smoke', 'final', 'export'):
        from .report import evaluate_cases, export

        if phase == 'smoke':
            parallel(args, phase, cases(phase))
            evaluate_cases(args.root, 'smoke', cases(phase))
            export(args.root, args.root / 'smoke_summary', 'smoke')
        elif phase == 'final':
            weight = selection(args)
            evaluate_cases(args.root, 'main', cases('main', weight))
        else:
            export(args.root, args.summary, 'main')
    else:
        for stage in ('smoke', 'pilot', 'main'):
            for name, _, _, _, limit in cases(stage, .01):
                directory = args.root / stage / name
                summary = directory / 'summary.json'
                progress = directory / 'progress.json'
                resume = directory / 'resume.json'
                if summary.exists():
                    state = json.loads(summary.read_text())
                    status = 'completed'
                elif progress.exists() or resume.exists():
                    state = json.loads((progress if progress.exists() else resume).read_text())
                    status = 'failure-recorded' if (directory / 'failure.json').exists() else 'checkpointed'
                else:
                    state = {'episode': 0}
                    status = 'started' if (directory / 'config.json').exists() else 'pending'
                print(stage, name, status, f'{state["episode"]}/{limit}')


if __name__ == '__main__':
    main()
