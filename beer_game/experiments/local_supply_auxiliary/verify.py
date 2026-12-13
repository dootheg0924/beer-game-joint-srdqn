"""Verify stored training budgets, frozen checkpoints and scalar physical costs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from beer_game.experiments.demand import file_hash, load_split
from beer_game.experiments.partner_diagnostics.data import write_json
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .__main__ import cases
from .model import AUXILIARY, SupplyGame, tf
from .report import read_npz, validated


def verify(root, phase):
    from argparse import Namespace
    from .data import SMOKE_SEED

    names = cases(phase)
    split_dir = root / 'splits'
    manifest = file_hash(split_dir / 'manifest.json')
    # Validate the fixed checkpoint identities before loading the final demand.
    checked = [(name, method, seed, *validated(root / phase / name, budget)[:2])
               for name, method, seed, _, budget in names]
    if phase == 'main':
        lock = json.loads((root / 'final_selection.json').read_text())
        if lock['split_manifest_sha256'] != manifest or set(lock['cases']) != {row[0] for row in checked}:
            raise ValueError('Final checkpoint selection lock differs from the evaluated campaign')
        for name, _, _, summary, _ in checked:
            directory = root / phase / name
            best = directory / summary['best']
            row = lock['cases'][name]
            digests = {path.name: file_hash(path) for path in sorted(best.glob('network.*'))}
            if (row['weights_sha256'] != digests or row['summary_sha256'] != file_hash(directory / 'summary.json')
                    or row['episode'] != summary['best_episode']):
                raise ValueError(f'Locked checkpoint changed for {name}')
        demand = load_split(split_dir, 'final')
    else:
        demand = np.random.default_rng(SMOKE_SEED).integers(0, 3, size=(4, 100), dtype=np.uint8)
    examples = update_count = interactions = episodes = available_targets = 0
    optimizer_steps_checked = 0
    schedules = {}
    for name, method, seed, summary, meta in checked:
        spec = meta['settings']
        config = spec['simulator']
        steps = spec['budget'] * config['Ttest']
        horizon = config['Ttest']
        if summary['interactions'] != steps or summary['updates'] != steps - config['minReplayMem'] + 1:
            raise ValueError(f'Training budget differs for {name}')
        if summary['schedule_sha256'] != schedules.setdefault(seed, summary['schedule_sha256']):
            raise ValueError(f'Unpaired demand or partner schedule for {name}')
        expected_labels = [max(0, horizon - delay) * (config['minReplayMem'] // horizon)
                           + max(0, config['minReplayMem'] % horizon - delay) for delay in (4, 8)]
        if method in AUXILIARY:
            np.testing.assert_array_equal(summary['normalizer_samples'], expected_labels)
        arr = read_npz(root / phase / name / 'final.npz')
        actual_count = arr['path_id'].size
        np.testing.assert_array_equal(arr['partners'], np.repeat(COMBINATIONS, len(demand)))
        np.testing.assert_array_equal(arr['path_id'], np.tile(np.arange(len(demand)), len(COMBINATIONS)))
        if arr['split_manifest_sha256'].item() != manifest or arr['checkpoint_episode'] != summary['best_episode']:
            raise ValueError(f'Final archive metadata differs for {name}')
        if method in AUXILIARY:
            np.testing.assert_array_equal(arr['mask'].sum(axis=0), [horizon - 4, horizon - 8])
            available_targets += int(arr['mask'].sum()) * actual_count
        episodes += actual_count
        interactions += steps
        update_count += summary['updates']
        with TemporaryDirectory() as scratch:
            game = SupplyGame(Namespace(**{**config, 'model_dir': scratch}))
            brain = game.players[WAREHOUSE].brain
            try:
                best = root / phase / name / summary['best'] / 'network'
                brain.saver.restore(brain.session, str(best.resolve()))
                best_step = (summary['best_episode'] * horizon - config['minReplayMem'] + 1)
                last = root / phase / name / summary['last'] / 'network'
                last_reader = tf.train.load_checkpoint(str(last.resolve()))
                last_step = last_reader.get_tensor(brain.global_step.name.split(':')[0])
                if brain.session.run(brain.global_step) != best_step or last_step != summary['updates']:
                    raise ValueError(f'Checkpoint optimizer steps differ from the training log: {name}')
                optimizer_steps_checked += 2
                if method in AUXILIARY:
                    mean, scale = brain.session.run([brain.mean, brain.scale])
                    np.testing.assert_array_equal(mean, arr['normalizer_mean'])
                    np.testing.assert_array_equal(scale, arr['normalizer_scale'])
                case_ids = np.arange(len(COMBINATIONS)) * len(demand)
                for idx in case_ids:
                    game.set_partners(arr['partners'][idx])
                    game.playGame(demand[0, :horizon], 'test')
                    np.testing.assert_array_equal(game.episode_cost / horizon, arr['stage_cost'][idx],
                                                  err_msg=f'{name}/{arr["partners"][idx]}')
                    examples += 1
                if len(brain.replayMemory) or brain.normalizer_fitted:
                    raise ValueError(f'Frozen scalar evaluation modified training state: {name}')
            finally:
                brain.train_writer.close()
                brain.session.close()
    return {'phase': phase, 'completed_runs': len(checked), 'training_interactions': interactions,
            'td_updates': update_count, 'final_episodes': episodes, 'frozen_scalar_cases_matched': examples,
            'optimizer_checkpoints_checked': optimizer_steps_checked,
            'valid_final_auxiliary_targets': available_targets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/local_supply_auxiliary'))
    parser.add_argument('--phase', choices=('smoke', 'main'), default='main')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify(args.root, args.phase)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
