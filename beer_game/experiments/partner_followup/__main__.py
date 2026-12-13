"""Run the frozen-model Beer Game follow-up analyses."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('robustness', 'probe', 'offline', 'supply', 'export'))
    parser.add_argument('--prior', type=Path, default=Path('logs/partner_diagnostics/full-64'))
    parser.add_argument('--checkpoints', type=Path, default=Path('logs/rq1-followup/long'))
    parser.add_argument('--output', type=Path, default=Path('logs/partner_followup/main'))
    parser.add_argument('--summary', type=Path, default=Path('results/partner_followup'))
    parser.add_argument('--seeds', type=int, nargs='+', choices=range(4, 9), default=[4, 5, 6, 7, 8])
    parser.add_argument('--reps', type=int, default=256)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.reps < 64 or args.reps % 64:
        parser.error('Workers must be positive and reps must be a multiple of 64')
    for key, value in {'CUDA_VISIBLE_DEVICES': '-1', 'TF_ENABLE_ONEDNN_OPTS': '0',
                       'TF_NUM_INTEROP_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                       'OMP_NUM_THREADS': '1'}.items():
        os.environ.setdefault(key, value)

    if args.phase == 'robustness':
        from .robustness import run_seed

        for seed in args.seeds:
            run_seed(args.prior, args.output / 'robustness' / f'seed-{seed}',
                     args.checkpoints / f'mixed-mixed-{seed}', seed, args.reps, args.workers, args.smoke)
    elif args.phase == 'probe':
        from .probe import run_probes

        run_probes(args.prior, args.checkpoints, args.output / 'probe', args.workers)
    elif args.phase == 'offline':
        from .offline import run_offline

        run_offline(args.prior, args.output / 'offline')
    elif args.phase == 'supply':
        from .supply import run_supply

        run_supply(args.prior, args.output / 'supply')
    else:
        from .report import export

        export(args.output, args.summary, args.seeds)


if __name__ == '__main__':
    main()
