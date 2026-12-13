"""Reproduce operational heterogeneity and frozen policy switching."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys


def configure():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'a1', 'smoke', 'collect', 'case', 'export', 'verify'))
    parser.add_argument('--prior', type=Path, default=Path('logs/local_supply_auxiliary'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--raw', type=Path, default=Path('logs/supply_when_where'))
    parser.add_argument('--summary', type=Path, default=Path('results/supply_when_where'))
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--case')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--replay', type=Path, help='compare a separately collected full run during verify')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('jobs must be positive')
    return args


def collect_cases(args, smoke):
    manifest = json.loads((args.raw / 'checkpoint_manifest.json').read_text())['cases']
    names = [name for name, row in manifest.items() if not smoke or row['training_seed'] == 4]

    def launch(name):
        directory = args.raw / ('smoke' if smoke else 'trajectories')
        directory.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-m', 'beer_game.experiments.supply_when_where', 'case',
                   '--prior', str(args.prior), '--raw', str(args.raw), '--case', name]
        if smoke:
            command.append('--smoke')
        with (directory / f'{name}.log').open('a') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        print(f'{name} returncode={result.returncode}', flush=True)
        return name if result.returncode else None

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failures = [name for name in pool.map(launch, names) if name is not None]
    if failures:
        raise SystemExit(f'Trajectory collection failed: {", ".join(failures)}')


def case(args):
    import numpy as np

    from beer_game.experiments.demand import file_hash
    from beer_game.experiments.partner_diagnostics.data import write_npz
    from .inputs import ROOT, frozen
    from .rollout import collect, provenance_time

    run = json.loads((args.raw / 'run.json').read_text())
    for path, digest in run['simulation_source_sha256'].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f'Simulation source differs from the prepared run: {path}')
    manifest_file = args.raw / 'checkpoint_manifest.json'
    demand_file = args.raw / 'demand.npy'
    demand_manifest = args.raw / 'demand_manifest.json'
    if file_hash(manifest_file) != run['checkpoint_manifest_sha256']:
        raise ValueError('Checkpoint manifest changed since preparation')
    if (file_hash(demand_manifest) != run['demand_manifest_sha256']
            or file_hash(demand_file) != json.loads(demand_manifest.read_text())['array_sha256']):
        raise ValueError('Demand or its manifest changed since preparation')
    entry = json.loads(manifest_file.read_text())['cases'][args.case]
    demand = np.load(demand_file, allow_pickle=False)
    if args.smoke:
        demand = demand[:4]
    output = args.raw / ('smoke' if args.smoke else 'trajectories') / f'{args.case}.npz'
    if output.is_file():
        with np.load(output, allow_pickle=False) as saved:
            if (saved['run_sha256'].item() != file_hash(args.raw / 'run.json')
                    or not np.array_equal(saved['demand'], demand)):
                raise ValueError(f'Existing trace does not match the locked run: {output}')
        return
    with frozen(args.prior, args.case, entry) as (_, brain):
        static, switch, coupled, opening = collect(brain, demand)
        trace = {f'{prefix}_{key}': value for prefix, arrays in (('static', static), ('switch', switch))
                 for key, value in arrays.items()}
        for prefix, arrays in (('static', static), ('switch', switch)):
            if 'prediction' in arrays:
                trace[f'{prefix}_prediction_error'] = np.where(arrays['mask'],
                                                               arrays['prediction'] - arrays['target'], np.nan)
        init = {f'opening_{field}': getattr(opening, field) for field in
                ('il', 'oo', 'ao', 'shipments', 'history', 'sterman')}
        info = {key: entry[key] for key in ('method', 'training_seed', 'selection_episode')}
        write_npz(output, **info, **init, **trace, **provenance_time(demand.shape[1]), demand=demand,
                  demand_path_id=np.arange(len(demand)), switch_at=opening.time, coupled=coupled,
                  run_sha256=file_hash(args.raw / 'run.json'))


def main():
    args = configure()
    for key, value in {'CUDA_VISIBLE_DEVICES': '-1', 'TF_ENABLE_ONEDNN_OPTS': '1', 'TF_NUM_INTEROP_THREADS': '1',
                       'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '3'}.items():
        os.environ.setdefault(key, value)
    if args.phase == 'prepare':
        from .inputs import prepare
        prepare(args.prior, args.data, args.raw, args.summary)
    elif args.phase == 'a1':
        from .a1 import run
        print(run(args.prior, args.summary / 'experiment_a', args.raw))
    elif args.phase == 'case':
        case(args)
    elif args.phase in ('collect', 'smoke'):
        collect_cases(args, args.phase == 'smoke')
        if args.phase == 'smoke':
            from .verify import verification
            verification(args.prior, args.raw, args.summary, smoke=True)
    elif args.phase == 'verify':
        from .verify import compare_replay, verification
        verification(args.prior, args.raw, args.summary)
        if args.replay:
            compare_replay(args.raw, args.replay, args.summary)
    else:
        from .report import export
        export(args.prior, args.raw, args.summary)


if __name__ == '__main__':
    main()
