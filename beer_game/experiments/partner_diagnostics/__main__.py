"""Collect, evaluate, and export independent Beer Game partner diagnostics."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

def configure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('all', 'collect', 'decision', 'identify', 'export'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--checkpoint', type=Path, help='validation-selected Mixed SRDQN run directory')
    parser.add_argument('--seed', type=int, default=2026121201)
    parser.add_argument('--paths', type=int, nargs=3, default=(256, 64, 64), metavar=('TRAIN', 'VAL', 'TEST'))
    parser.add_argument('--horizon', type=int, default=100)
    parser.add_argument('--times', type=int, nargs='+', default=(12, 44, 76))
    parser.add_argument('--reps', type=int, default=32)
    parser.add_argument('--train-stride', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.phase == 'export':
        if args.summary is None:
            parser.error('export requires --summary')
    elif (min(*args.paths, args.train_stride, args.workers) < 1 or args.seed < 0
          or args.horizon < 3 or args.horizon > 32767 or args.reps < 8 or args.reps % 4
          or not 0 <= min(args.times) <= max(args.times) < args.horizon
          or len(set(args.times)) != len(args.times)):
        parser.error('Require positive counts, reps divisible by four (at least eight), and distinct in-horizon times')
    return args


def main():
    args = configure()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '-1')
    os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
    os.environ.setdefault('TF_NUM_INTEROP_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    if args.phase == 'export':
        from .report import export
        export(args.output, args.summary)
        return

    import numpy as np

    from .data import (BEHAVIORS, HISTORY_LENGTHS, collect, derived_seed, generate_paths,
                       write_json, write_npz)

    from beer_game.experiments.demand import BUNDLED_DEMAND, demand_hash
    from beer_game.experiments.train import source_commit
    from .simulation import Rules, checkpoint_info, frozen_policy, simulator_config

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_info(args.checkpoint) if args.checkpoint else None
    behaviors = BEHAVIORS if checkpoint else BEHAVIORS[:1]
    rules = Rules(simulator_config(args.seed, args.horizon))
    manifest = output / 'manifest.json'
    settings = {
        'experiment_id': f'partner-diagnostics-{args.seed}', 'seed': args.seed,
        'path_counts': list(args.paths), 'horizon': args.horizon, 'snapshot_times': list(args.times),
        'replications': args.reps, 'train_stride': args.train_stride, 'history_lengths': list(HISTORY_LENGTHS),
        'behaviors': list(behaviors), 'inspection_checkpoint': checkpoint,
        'workers': args.workers, 'simulator': vars(rules.config),
        'versions': {name: version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'tensorflow', 'matplotlib')},
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path(__file__).with_name(name) for name in
                           ('simulation.py', 'data.py', 'decision.py', 'identify.py', '__main__.py')]},
    }
    if manifest.is_file():
        previous = json.loads(manifest.read_text())['settings']
        if previous != json.loads(json.dumps(settings)):
            raise ValueError('Resume settings or code differ. Use the original settings or choose a new output.')
    else:
        write_json(manifest, {'settings': settings, 'source_commit': source_commit(),
                              'python': sys.version, 'command_arguments': sys.argv[1:],
                              'environment': {name: os.environ.get(name) for name in
                                              ('CUDA_VISIBLE_DEVICES', 'OPENBLAS_NUM_THREADS',
                                               'TF_ENABLE_ONEDNN_OPTS', 'TF_NUM_INTEROP_THREADS')}})

    path_file = output / 'paths.npz'
    if args.phase in ('all', 'collect'):
        if path_file.exists():
            with np.load(path_file, allow_pickle=False) as file:
                paths = dict(file)
        else:
            excluded = set()
            exclusion_counts = {}
            if checkpoint and args.horizon == 100:
                saved = json.loads((args.checkpoint / 'config.json').read_text())
                split = saved['provenance']['split']
                for name, item in split['splits'].items():
                    excluded.update(p['sha256'] for p in item['paths'])
                    exclusion_counts[f'rq1_{name}'] = len(item['paths'])
                # RQ1 trained on the bundled data. Check exact path overlap when available.
                for name in BUNDLED_DEMAND:
                    path = Path(saved['run']['data_dir']) / name
                    if path.is_file():
                        source = np.load(path, mmap_mode='r')
                        excluded.update(demand_hash(p) for p in source[:, :args.horizon])
                        exclusion_counts[name] = len(source)
            paths = generate_paths(args.seed, args.paths, args.horizon, excluded)
            write_json(output / 'path_generation.json', {'excluded_source_counts': exclusion_counts,
                                                         'excluded_unique_paths': len(excluded)})
            write_npz(path_file, **paths)

    for behavior in behaviors:
        data_path = output / 'rollouts' / f'{behavior}.npz'
        snapshot_files = {t: output / 'snapshots' / f'{behavior}-{t:04}.npz' for t in args.times}
        if args.phase in ('all', 'collect') and not all(p.exists() for p in (data_path, *snapshot_files.values())):
            model_dir = args.checkpoint if behavior == 'mixed' else None
            with frozen_policy(model_dir, args.workers) as policy:
                dataset, snapshots = collect(rules, paths, behavior, policy, list(args.times))
            write_npz(data_path, experiment_id=settings['experiment_id'], **dataset)
            for t, columns in snapshots.items():
                write_npz(snapshot_files[t], experiment_id=settings['experiment_id'], **columns)
            print(f'Collected {behavior}: {len(dataset["episode_id"])} episodes', flush=True)

    if args.phase in ('all', 'decision'):
        from .decision import branch_costs

        jobs = []
        for behavior in behaviors:
            for t in args.times:
                with np.load(output / 'snapshots' / f'{behavior}-{t:04}.npz', allow_pickle=False) as file:
                    n_cases = len(file['snapshot_id'])
                for start in range(0, n_cases, 8):
                    result = output / 'decision' / f'{behavior}-{t:04}-{start:04}.npz'
                    if not result.exists():
                        jobs.append((behavior, t, start, result))
        if jobs:
            with frozen_policy(args.checkpoint, args.workers) as policy:
                active = None
                for behavior, t, start, file in jobs:
                    key = behavior, t
                    if active != key:
                        with np.load(output / 'snapshots' / f'{behavior}-{t:04}.npz', allow_pickle=False) as source:
                            snapshots = dict(source)
                        active = key
                        print(f'Decision {behavior}, t={t}', flush=True)
                    chunk = {key: value[..., start:start + 8] if key in ('il', 'oo', 'ao', 'shipments')
                             else value[start:start + 8] for key, value in snapshots.items() if value.ndim}
                    result = branch_costs(rules, chunk, behaviors, policy, args.seed, args.reps)
                    write_npz(file, experiment_id=settings['experiment_id'], **result)

    if args.phase in ('all', 'identify'):
        from .decision import TARGETS
        from .identify import fit_predict

        for behavior in behaviors:
            with np.load(output / 'rollouts' / f'{behavior}.npz', allow_pickle=False) as file:
                dataset = dict(file)
            for target in TARGETS:
                for length in HISTORY_LENGTHS:
                    file = output / 'identify' / f'{behavior}-{target}-{length:02}.npz'
                    if not file.exists():
                        seed = derived_seed(args.seed, 3, BEHAVIORS.index(behavior), list(TARGETS).index(target),
                                            length) % (2**32)
                        predictions = fit_predict(dataset, target, length, seed, args.train_stride, args.workers)
                        write_npz(file, experiment_id=settings['experiment_id'], **predictions)
                        print(f'Identifiability {behavior}, {target}, history {length}', flush=True)
    if args.phase == 'all' and args.summary:
        from .report import export
        export(output, args.summary)


if __name__ == '__main__':
    main()
