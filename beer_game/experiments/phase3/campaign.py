"""Stage gates and reproducible candidate selection for Phase 3."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_csv, write_json

from .frozen import read, verify_mixed_reuse
from .probe import analyze
from .report import report, sources
from .synthesis import synthesize
from .targets import PHASE_A, PHASE_B, variant
from .train import run_dir


def fix_environment():
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TF_NUM_INTEROP_THREADS'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')


def group(root, data, workers, jobs, *, smoke=False):
    process = root / 'process'
    process.mkdir(parents=True, exist_ok=True)

    def one(job):
        case, name, seed, budget = job
        directory = run_dir(root, case, name, seed, smoke=smoke)
        summary = directory / 'summary.json'
        if summary.exists() and read(summary)['episode'] >= budget:
            return
        if name == 'mixed' and seed == 4 and not smoke and (root / 'reuse' / case / 'mixed-s4.json').exists():
            return
        cmd = [sys.executable, '-m', 'beer_game.experiments.phase3', '--root', str(root),
               '--data-dir', str(data), '--case', case, '--variant', name, '--seed', str(seed), '--stop-after', str(budget)]
        if smoke:
            cmd.append('--smoke')
        logfile = process / f'campaign-{case}-{name}-s{seed}-{"smoke" if smoke else budget}.log'
        with logfile.open('a', encoding='utf-8') as stream:
            stream.write(f'Starting {case}/{name}/s{seed}, budget={budget}\n')
            stream.flush()
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f'Finished {case}/{name}/s{seed}, budget={budget}', flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Collect every result while allowing independent jobs to finish on an error.
        failures = []
        for job, future in [(job, pool.submit(one, job)) for job in jobs]:
            try:
                future.result()
            except subprocess.CalledProcessError as exc:
                failures.append((job, exc.returncode))
    if failures:
        raise RuntimeError(f'Failed training jobs: {failures}')


def locate(root, case, names, seeds, budget):
    completed = {(c, n, s): summary for c, n, s, _, summary, _ in sources(root)}
    jobs = [(case, name, seed) for name in names for seed in seeds]
    missing = [job for job in jobs if completed.get(job, {}).get('episode') != budget]
    if missing:
        raise ValueError(f'Expected {budget}-episode checkpoints: {missing}')


def select_a(rows):
    learned = [name for name in PHASE_A if name.startswith('joint-')]
    selection = []
    for name in learned:
        values = [row for row in rows if row['case'] == 'basic' and row['model'] == name and row['episodes'] == 5000]
        if {row['seed'] for row in values} != {4, 5}:
            raise ValueError(f'Both Phase 3A seeds are required for {name}')
        selection.append({
            'candidate': name, 'mean_best': sum(p['best'] for p in values) / 2.,
            'mean_tail_median': sum(p['tail_median'] for p in values) / 2.,
        })
    selection.sort(key=lambda row: (row['mean_best'], row['mean_tail_median'], row['candidate']))
    return selection


def select_b(rows):
    available = {r['model']: r for r in rows if r['case'] == 'basic' and r['seed'] == 4 and r['episodes'] == 5000}
    candidates = []
    for name in PHASE_B:
        if not name.startswith('joint-'):
            continue
        z = variant(name).latent
        matched = f'matched-z{z}'
        candidates.append({'candidate': name, 'control': matched,
                           'matched_minus_joint': available[matched]['best'] - available[name]['best'],
                           'best': available[name]['best'], 'latent': z})
    return sorted(candidates, key=lambda r: (-r['matched_minus_joint'], r['best'], r['latent'], r['candidate']))


def smoke_report(root, output):
    rows = [{"model": name, "episode": summary["episode"], "updates": summary["updates"],
             "parameters": summary["inference_parameters"], "best": summary["validation_cost"]}
            for _, name, _, _, summary, _ in sources(root, 'smoke')]
    if rows:
        write_csv(output / 'smoke.csv', rows)


def campaign(root, data, output, phase25, stage, workers):
    output.mkdir(parents=True, exist_ok=True)
    if stage in ('smoke', 'all'):
        group(root, data, workers, [('basic', name, 4, 3) for name in PHASE_A], smoke=True)
        smoke_report(root, output)
    if stage in ('a', 'all'):
        smoke_report(root, output)
        try:
            verify_mixed_reuse(root, data, phase25, 'basic')
        except (OSError, ValueError, AssertionError) as error:
            (root / 'reuse' / 'basic' / 'mixed-s4.json').unlink(missing_ok=True)
            print(f'Basic Mixed reuse unavailable; training a fresh control ({error})', flush=True)
        group(root, data, workers, [('basic', name, seed, 5000) for seed in (4, 5) for name in PHASE_A])
        locate(root, 'basic', PHASE_A, (4, 5), 5000)
        rows = report(root, data, output)
        write_json(output / 'selection_a.json', {'rule': 'mean best, mean tail median, name', 'table': select_a(rows)})
    if stage in ('b', 'all'):
        locate(root, 'basic', PHASE_A, (4, 5), 5000)
        group(root, data, workers, [('basic', name, 4, 5000) for name in PHASE_B])
        locate(root, 'basic', PHASE_B, (4,), 5000)
        rows = report(root, data, output)
        ranking = select_b(rows)
        first = ranking[0]
        write_json(output / 'selection_b.json', {'rule': 'matched-minus-joint, best, latent, name',
                                                'table': ranking, 'replicate': first})
        group(root, data, workers, [('basic', first[key], 5, 5000) for key in ('candidate', 'control')])
        report(root, data, output)
    if stage in ('c', 'all'):
        selection = read(output / 'selection_b.json')['replicate']
        locate(root, 'basic', PHASE_B, (4,), 5000)
        locate(root, 'basic', (selection['candidate'], selection['control']), (5,), 5000)
        analyze(root, data, output)
        synthesize(output)
    if stage in ('d', 'all'):
        if not (output / 'probe_manifest.json').exists():
            raise ValueError('Complete the common-data analysis before the Normal campaign')
        a = read(output / 'selection_a.json')['table']
        b = read(output / 'selection_b.json')['replicate']
        primary = next(row['candidate'] for row in a if row['candidate'] != 'joint-nearfar-z16')
        normal = tuple(dict.fromkeys(('mixed', 'matched-z16', 'joint-nearfar-z16', primary, b['candidate'], b['control'])))
        write_json(output / 'selection_normal.json', {
            'variants': normal, 'phase_a_table_sha256': file_hash(output / 'selection_a.json'),
            'phase_b_table_sha256': file_hash(output / 'selection_b.json'), 'episodes': 5000, 'seeds': [4, 5],
        })
        try:
            verify_mixed_reuse(root, data, phase25, 'normal')
        except (OSError, ValueError, AssertionError) as error:
            (root / 'reuse' / 'normal' / 'mixed-s4.json').unlink(missing_ok=True)
            print(f'Normal Mixed reuse unavailable; training a fresh control ({error})', flush=True)
        group(root, data, workers, [('normal', name, seed, 5000) for seed in (4, 5) for name in normal])
        locate(root, 'normal', normal, (4, 5), 5000)
        report(root, data, output, frozen=True)


if __name__ == '__main__':
    fix_environment()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'a', 'b', 'c', 'd', 'all'))
    parser.add_argument('--root', type=Path, default=Path('logs/phase3'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/phase3'))
    parser.add_argument('--phase25', type=Path, default=Path('logs/phase25'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    campaign(args.root, args.data_dir, args.output, args.phase25, args.stage, args.workers)
