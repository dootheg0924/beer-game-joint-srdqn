"""Run frozen ordering-policy and action-quality experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

MODULE = 'beer_game.experiments.local_supply_ordering'
ENV = {'CUDA_VISIBLE_DEVICES': '-1', 'TF_ENABLE_ONEDNN_OPTS': '1', 'TF_NUM_INTEROP_THREADS': '1',
       'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '3'}


def parallel(args, stage, keys):
    directory = args.root / 'jobs' / stage
    directory.mkdir(parents=True, exist_ok=True)

    def launch(key):
        command = [sys.executable, '-m', MODULE, stage, '--case', str(key),
                   '--prior', str(args.prior), '--root', str(args.root), '--data', str(args.data)]
        with (directory / f'{key}.log').open('a') as file:
            result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=False)
        print(f'{stage} {key} exit={result.returncode}', flush=True)
        return key, result.returncode

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failures = [key for key, code in pool.map(launch, keys) if code]
    if failures:
        raise SystemExit(f'{stage} incomplete: {failures}. See {directory}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'smoke', 'smoke-one', 'policy', 'policy-one',
                                     'context', 'context-one', 'export', 'verify', 'verify-one'))
    p.add_argument('--prior', type=Path, default=Path('logs/local_supply_auxiliary'))
    p.add_argument('--root', type=Path, default=Path('logs/local_supply_ordering'))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--summary', type=Path, default=Path('results/local_supply_ordering'))
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--case')
    args = p.parse_args()
    if args.jobs < 1:
        p.error('--jobs must be positive')
    os.environ.update(ENV)
    stage = args.stage
    if stage in ('smoke', 'policy', 'context', 'verify'):
        design = json.loads((args.root / 'design.json').read_text())
        parallel(args, f'{stage}-one', design['original_seeds'])
        return
    if stage == 'prepare':
        from .inputs import prepare

        prepare(args)
    elif stage in ('smoke-one', 'policy-one'):
        from .policy import run_seed

        run_seed(args, int(args.case), smoke=stage == 'smoke-one')
    elif stage == 'context-one':
        from .supply import run_seed

        run_seed(args, int(args.case))
    elif stage == 'export':
        from .analysis import export

        export(args)
    else:
        from .verify import verify

        verify(args, int(args.case))


if __name__ == '__main__':
    main()
