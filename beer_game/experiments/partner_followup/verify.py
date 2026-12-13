"""Verify provenance, shared sample keys and an independent replay of fixed-horizon shards."""
import argparse
import json
from pathlib import Path

import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.experiments.partner_diagnostics.simulation import Rules, simulator_config

from .robustness import COMMON_HORIZON, distributor_costs, snapshot_chunk
from .shared import MIXED_SEEDS, SEED, TIMES, frozen_brain, greedy, load


def verify(raw, prior, workers):
    source_files = 0
    for directory in ('probe', 'offline', 'supply'):
        settings = json.loads((raw / directory / 'manifest.json').read_text())['settings']
        for name, digest in settings['inputs_sha256'].items():
            if file_hash(prior / name) != digest:
                raise ValueError(f'Diagnostic artifact changed: {name}')
            source_files += 1
        for checkpoint in settings.get('checkpoint', []):
            verify_checkpoint(checkpoint)

    snapshot_count, seed4_draws, replay_draws = 0, 0, 0
    reference = {}
    for seed in MIXED_SEEDS:
        root = raw / 'robustness' / f'seed-{seed}'
        settings = json.loads((root / 'manifest.json').read_text())['settings']
        verify_checkpoint(settings['checkpoint'])
        for key, name in (('paths_sha256', 'paths.npz'), ('manifest_sha256', 'manifest.json')):
            if settings[key] != file_hash(prior / name):
                raise ValueError(f'Raw input changed: {name}')
        rules = Rules(simulator_config(SEED, 100))
        with frozen_brain(Path(settings['checkpoint']['directory']), workers) as brain:
            for t in TIMES:
                snaps = (prior / 'snapshots' / f'mixed-{t:04}.npz' if seed == 4 else
                         root / f'snapshot-{t}.npz')
                snapshots = load(snaps)
                for offset in range(0, 128, 8):
                    case = load(root / 'decision' / f'{t:03}-{offset:04}.npz')
                    sample = snapshot_chunk(snapshots, offset)
                    for key in ('snapshot_id', 'demand_path_id', 'partner_combination'):
                        np.testing.assert_array_equal(case[key], sample[key])
                    if seed == 4:
                        older = load(prior / 'decision' / f'mixed-{t:04}-{offset:04}.npz')
                        np.testing.assert_array_equal(case['remaining_cost'], older['cost'][:, 1, 1].sum(axis=-1))
                        seed4_draws += case['remaining_cost'].size
                        reference[t, offset] = case['future_demand_seed']
                    else:
                        np.testing.assert_array_equal(case['future_demand_seed'], reference[t, offset])
                    if offset == 0:
                        replay = distributor_costs(rules, sample, greedy(brain), COMMON_HORIZON, settings['reps'])
                        np.testing.assert_array_equal(case['fixed_cost'], replay['fixed_cost'])
                        np.testing.assert_array_equal(case['remaining_cost'], replay['remaining_cost'])
                        replay_draws += case['fixed_cost'].size
                    snapshot_count += len(case['snapshot_id'])

    receipt = [load(raw / 'offline' / f'{target}.npz') for target in ('retailer', 'distributor')]
    np.testing.assert_array_equal(receipt[0]['snapshot_id'], receipt[1]['snapshot_id'])
    np.testing.assert_array_equal(receipt[0]['heldout_cost'][:, (0, 3)], receipt[1]['heldout_cost'][:, (0, 3)])
    return {'verified_source_file_references': source_files, 'verified_snapshot_shard_rows': snapshot_count,
            'original_seed4_cost_draws_exact': seed4_draws, 'independent_replay_fixed_cost_draws_exact': replay_draws,
            'matched_factual_snapshot_pairs': len(receipt[0]['snapshot_id']), 'checkpoint_hashes_verified': True}


def verify_checkpoint(checkpoint):
    for name, digest in checkpoint['sha256'].items():
        path = Path(checkpoint['directory']) / name
        if file_hash(path) != digest:
            raise ValueError(f'Checkpoint input changed: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('logs/partner_followup/main'))
    parser.add_argument('--prior', type=Path, default=Path('logs/partner_diagnostics/full-64'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    result = verify(args.raw, args.prior, args.workers)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
