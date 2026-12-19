"""Recover the Phase 2 train/validation inputs and extend validation to period 101."""
from pathlib import Path
import json

import numpy as np

from beer_game.experiments.demand import file_hash
from beer_game.experiments.partner_diagnostics.data import atomic_write
from beer_game.experiments.phase2.cases import PRIMARY
from beer_game.experiments.phase2.datasets import generate, verify_split


PUBLISHED = Path(__file__).resolve().parents[3] / 'results/phase2/datasets.json'


def inputs(case, folder, data_dir):
    published = json.loads(PUBLISHED.read_text())[case]
    directory = folder / case
    directory.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for name in ('train', 'validation'):
        spec = published['manifest']['splits'][name]
        if not spec.get('bundled'):
            path = directory / spec['file']
            if not path.exists():
                rows = generate(case, *spec['shape'], spec['seed'])
                atomic_write(path, lambda stream: np.save(stream, rows, allow_pickle=False), binary=True)
        inputs[name] = verify_split(directory, spec, data_dir)
    validation = inputs['validation']
    seed = 2026122500 + PRIMARY.index(case)
    if case == 'classic':
        suffix = np.full((len(validation), 1), 8, dtype=validation.dtype)
    else:
        suffix = generate(case, len(validation), 1, seed)
    validation_101 = np.column_stack((validation, suffix)).astype('<i4', copy=False)
    path = directory / 'validation_101.npy'
    if not path.exists():
        atomic_write(path, lambda stream: np.save(stream, validation_101, allow_pickle=False), binary=True)
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), validation_101)
    manifest = {
        'phase2_manifest_sha256': published['manifest_sha256'],
        'train': published['manifest']['splits']['train'],
        'validation_100': published['manifest']['splits']['validation'],
        'validation_101': {'seed_for_suffix': None if case == 'classic' else seed,
                           'file': path.name, 'sha256': file_hash(path), 'shape': list(validation_101.shape)},
        'generator_sha256': file_hash(Path(__file__)),
    }
    return inputs['train'], validation_101, manifest
