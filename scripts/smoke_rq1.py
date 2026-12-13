"""Exercise split generation, AM training, and frozen final evaluation on the CPU."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from beer_game.experiments.demand import generate, load_split


def smoke(repository):
    python_path = os.pathsep.join(filter(None, (str(repository), os.environ.get('PYTHONPATH'))))
    environment = {
        **os.environ,
        'CUDA_VISIBLE_DEVICES': '-1',
        'MPLBACKEND': 'Agg',
        'PYTHONPATH': python_path,
        'OMP_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1',
        'TF_NUM_INTEROP_THREADS': '1',
    }
    with TemporaryDirectory(prefix='rq1-smoke-') as scratch:
        root = Path(scratch)
        with ZipFile(repository / 'datasets' / 'data.zip') as archive:
            archive.extractall(root)
        data, splits, run, output = root / 'data', root / 'splits', root / 'run', root / 'final.npz'
        generate(data, splits, horizon=100, split_specs={'validation': (71001, 2), 'final': (71002, 2)})

        subprocess.run([
            sys.executable, '-m', 'beer_game.experiments.train',
            '--model', 'am', '--partners', 'BBB', '--seed', '19', '--episodes', '3',
            '--warmup', '64', '--target-interval', '100', '--validate-every', '2',
            '--validation-paths', '2', '--test-paths', '2', '--diagnostics-every', '1',
            '--validation-only', '--data-dir', str(data), '--split-dir', str(splits), '--output', str(run),
        ], cwd=root, env=environment, check=True)
        subprocess.run([
            sys.executable, '-m', 'beer_game.evaluation.trajectory', str(run), 'final', str(output),
            '--split-dir', str(splits),
        ], cwd=root, env=environment, check=True)

        summary = json.loads((run / 'summary.json').read_text())
        saved = json.loads((run / 'config.json').read_text())
        np.testing.assert_equal(summary['updates'], 237)
        np.testing.assert_equal(shlex.split(saved['provenance']['command'])[1:3],
                                ['-m', 'beer_game.experiments.train'])
        with np.load(output) as rollout:
            np.testing.assert_array_equal(rollout['demand'], load_split(splits, 'final'))
            np.testing.assert_equal(rollout['checkpoint_episode'].item(), summary['best_episode'])
            np.testing.assert_equal(rollout['cost'].shape, (2, 100, 4))
            np.testing.assert_equal(rollout['prediction'].shape, (2, 100, 2, 3))
            np.testing.assert_array_equal(rollout['action_index'], rollout['q_values'].argmax(axis=-1))
        print('CPU smoke passed: 237 updates and frozen evaluation on two independent demand paths.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    smoke(Path(__file__).resolve().parents[1])
