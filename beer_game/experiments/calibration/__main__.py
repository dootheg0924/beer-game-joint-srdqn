"""Run the Phase 2.5 validation-only calibration."""
import argparse
import os
from pathlib import Path


def main():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    from beer_game.experiments.phase2.cases import PRIMARY
    from .train import PARTNERS, consume

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/phase25'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--case', choices=PRIMARY, required=True)
    parser.add_argument('--partners', choices=PARTNERS, required=True)
    parser.add_argument('--seed', type=int, default=4)
    parser.add_argument('--stop-after', type=int, required=True)
    parser.add_argument('--exploration-episodes', type=int, default=5000)
    parser.add_argument('--validate-every', type=int, default=200)
    args = parser.parse_args()
    consume(args.root, args.data_dir, args.case, args.partners, args.seed, args.stop_after,
            exploration=args.exploration_episodes, interval=args.validate_every)


if __name__ == '__main__':
    main()
