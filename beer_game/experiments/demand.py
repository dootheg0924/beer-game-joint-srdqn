"""Generate and verify disjoint Warehouse demand splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

LEGACY_VALIDATION_PATHS = 16
BUNDLED_DEMAND = ('demandTr0-3.npy', 'demandTs0-3.npy')
SPLIT_SPECS = {'validation': (2026121001, 32), 'final': (2026121002, 100),
               'prediction_train': (2026121003, 32)}


def demand_hash(path):
    return hashlib.sha256(np.asarray(path, dtype=np.uint8).tobytes()).hexdigest()


def file_hash(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def verify_bundled_sources(data_dir, manifest):
    for name in BUNDLED_DEMAND:
        path = data_dir / name
        if file_hash(path) != manifest['bundled_sources'][name]:
            raise ValueError(f'Bundled demand checksum mismatch: {path}')


def load_split(directory, name):
    manifest = json.loads((directory / 'manifest.json').read_text())
    split = manifest['splits'][name]
    path = directory / f'{name}.npy'
    if file_hash(path) != split['array_sha256']:
        raise ValueError(f'Demand array checksum mismatch: {path}')
    paths = np.load(path, allow_pickle=False)
    if paths.shape != (len(split['paths']), manifest['horizon']):
        raise ValueError(f'Unexpected demand array shape: {path}')
    return paths


def generate(data_dir, output, horizon, *, split_specs=SPLIT_SPECS):
    prior = set()
    source_sha = {}
    for name in BUNDLED_DEMAND:
        file = data_dir / name
        data = np.load(file, mmap_mode='r')
        if data.shape[1] < horizon:
            raise ValueError(f'{name} does not support a horizon of {horizon}')
        prior.update(demand_hash(path) for path in data[:, :horizon])
        source_sha[name] = file_hash(file)
    manifest = {'horizon': horizon, 'bundled_sources': source_sha,
                'legacy_unique_paths': len(prior), 'splits': {}}
    output.mkdir(parents=True)
    for name, (seed, count) in split_specs.items():
        rng = np.random.default_rng(seed)
        rows, paths = [], []
        for path_id in range(count):
            demand = rng.integers(0, 3, size=horizon, dtype=np.uint8)
            digest = demand_hash(demand)
            if digest in prior:
                raise ValueError(f'Overlapping demand in {name}: path {path_id}')
            prior.add(digest)
            rows.append({'id': path_id, 'sha256': digest})
            paths.append(demand)
        path = output / f'{name}.npy'
        np.save(path, paths)
        manifest['splits'][name] = {'seed': seed, 'paths': rows,
                                    'array_sha256': file_hash(path)}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--horizon', type=int, default=100)
    args = parser.parse_args()
    generate(args.data_dir, args.output, args.horizon)
