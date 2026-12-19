"""Prepare, verify, train and evaluate the Phase 2 Beer Game benchmark."""
import argparse
import json
import os
from pathlib import Path


def main():
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from beer_game.experiments.partner_diagnostics.data import write_json
    from beer_game.experiments.local_supply_auxiliary.model import METHODS
    from beer_game.simulator.layout import STAGES, WAREHOUSE

    from .cases import CASES, PRIMARY
    from .datasets import prepare
    from .reference import reference
    from .runs import LITERATURE, evaluate_run, run_directory, run_spec, train

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/phase2'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'reference', 'smoke'):
        sub = commands.add_parser(command)
        sub.add_argument('--case', choices=CASES, action='append')
        if command != 'prepare':
            sub.add_argument('--report', type=Path)
        if command == 'smoke':
            sub.add_argument('--track', choices=('literature', 'auxiliary'), default='auxiliary')
            sub.add_argument('--seed', type=int, default=4)
    run = commands.add_parser('train')
    run.add_argument('--case', choices=CASES, required=True)
    run.add_argument('--track', choices=('literature', 'auxiliary'), required=True)
    run.add_argument('--method', choices=METHODS, default='mixed')
    run.add_argument('--partner', choices=('mixed', *LITERATURE))
    run.add_argument('--role', choices=STAGES, default='warehouse')
    run.add_argument('--seed', type=int, default=4)
    run.add_argument('--episodes', type=int, required=True)
    frozen = commands.add_parser('evaluate')
    frozen.add_argument('directory', type=Path)
    frozen.add_argument('--split', choices=('validation', 'final', 'smoke_eval'), default='validation')
    frozen.add_argument('--checkpoint', choices=('best', 'last'), default='best')
    frozen.add_argument('--condition', action='append')
    args = parser.parse_args()
    dataset_root = args.root / 'datasets'

    if args.command == 'prepare':
        for case in args.case or PRIMARY:
            print(prepare(dataset_root, case, args.data_dir))
        return
    if args.command == 'reference':
        result = reference(dataset_root, args.data_dir, args.case or PRIMARY)
    elif args.command == 'smoke':
        result = {}
        comparisons = ([(method, 'mixed') for method in METHODS] if args.track == 'auxiliary'
                       else [('mixed', partner) for partner in LITERATURE])
        for case in args.case or PRIMARY:
            for method, partner in comparisons:
                spec = run_spec(case, args.track, method, partner, WAREHOUSE, args.seed, 8, smoke=True)
                manifest = prepare(dataset_root, case, args.data_dir)
                directory = run_directory(args.root, spec)
                summary = train(directory, spec, manifest, args.data_dir)
                evaluation = evaluate_run(directory, manifest, args.data_dir, 'smoke_eval')
                result[f'{case}/{method}/{partner}'] = {'training': summary, 'evaluation': evaluation}
    elif args.command == 'train':
        partner = args.partner or ('mixed' if args.track == 'auxiliary' else 'BBB')
        spec = run_spec(args.case, args.track, args.method, partner, STAGES.index(args.role),
                        args.seed, args.episodes)
        manifest = prepare(dataset_root, args.case, args.data_dir)
        directory = run_directory(args.root, spec)
        result = {'directory': str(directory), **train(directory, spec, manifest, args.data_dir)}
    else:
        settings = json.loads((args.directory / 'run.json').read_text())['lock']['settings']
        manifest = dataset_root / CASES[settings['case']].demand / 'manifest.json'
        result = evaluate_run(args.directory, manifest, args.data_dir, args.split, args.checkpoint, args.condition)
    if getattr(args, 'report', None):
        write_json(args.report, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
