"""Train one Phase 3 variant on the Phase 2.5 benchmark."""
import argparse
import os
from pathlib import Path


def main():
    for name, value in {
        'CUDA_VISIBLE_DEVICES': '-1', 'TF_CPP_MIN_LOG_LEVEL': '2', 'MPLBACKEND': 'Agg',
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'TF_NUM_INTEROP_THREADS': '1',
    }.items():
        os.environ.setdefault(name, value)
    from .targets import PHASE_A, PHASE_B
    from .train import train
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/phase3'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--case', choices=('basic', 'normal'), default='basic')
    parser.add_argument('--variant', choices=(*PHASE_A, *PHASE_B), required=True)
    parser.add_argument('--seed', type=int, default=4)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    stop = (3 if args.smoke else 5000) if args.stop_after is None else args.stop_after
    train(args.root, args.data_dir, args.case, args.variant, args.seed, stop, smoke=args.smoke)


if __name__ == '__main__':
    main()
