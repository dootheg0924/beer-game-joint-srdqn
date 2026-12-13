"""Fit the same linear readout to frozen representations of identical histories."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from beer_game.experiments.partner_diagnostics.data import features, write_npz
from .shared import checkpoint_record, file_records, frozen_brain, load, lock_run

PROBES = ('history', 'mixed_hidden', 'am_embedding', 'mixed_hidden_plus_am')
TARGETS = ('retailer', 'distributor')
PENALTIES = (.03, 1.)


def hidden_tensor(brain):
    name = f'Q-layer{brain.config.NoHiLayer}/Wx_plus_b/activation:0'
    return brain.QValue.graph.get_tensor_by_name(name)


def extract(brain, histories, embeddings=False):
    tensors = brain.online_embeddings if embeddings else [hidden_tensor(brain)]
    arrays = []
    for start in range(0, len(histories), 4096):
        batch = histories[start:start + 4096].reshape(-1, 10, 5)
        outputs = brain.session.run(tensors, {brain.stateInput: batch})
        arrays.append(np.concatenate(outputs, axis=1))
    result = np.concatenate(arrays)
    if not embeddings:
        weights, bias = brain.session.run([brain.W_fc[-1], brain.b_fc[-1]])
        expected = brain.session.run(brain.QValue, {brain.stateInput: histories[:128].reshape(-1, 10, 5)})
        np.testing.assert_allclose(result[:128] @ weights + bias, expected, atol=1e-5, rtol=1e-5)
    return result


def probe_inputs(rollout):
    histories, episode, period, split = [], [], [], []
    n_periods = rollout['observations'].shape[1]
    for name, stride in (('train', 4), ('validation', 1), ('test', 1)):
        rows = np.flatnonzero(rollout['split'] == name)
        times = np.arange(0, n_periods, stride)
        histories.append(features(rollout['observations'][rows], 10, stride))
        episode.extend(np.repeat(rows, len(times)))
        period.extend(np.tile(times, len(rows)))
        split.extend(np.full(len(rows) * len(times), name))
    return np.concatenate(histories), np.asarray(episode), np.asarray(period), np.asarray(split)


def fit_probe(matrix, target, split):
    train, val, test = (split == name for name in ('train', 'validation', 'test'))
    scores = []
    for c in PENALTIES:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))
        model.fit(matrix[train], target[train])
        scores.append(log_loss(target[val], model.predict_proba(matrix[val])[:, 1], labels=[0, 1]))
        if len(scores) == 1 or scores[-1] < min(scores[:-1]):
            best = model
    return best.predict_proba(matrix[test])[:, 1], scores


def run_probes(prior, checkpoints, output, workers):
    mixed, am = [checkpoints / f'{model}-mixed-4' for model in ('mixed', 'am')]
    source = [prior / 'rollouts' / f'{behavior}.npz' for behavior in ('base_stock', 'mixed')]
    lock_run(output / 'manifest.json', {
        'checkpoint': [checkpoint_record(path, model, 4) for path, model in ((mixed, 'mixed'), (am, 'am'))],
        'inputs_sha256': file_records(source, prior), 'prior': str(prior), 'workers': workers,
        'history_length': 10, 'train_stride': 4, 'penalties': PENALTIES,
    })
    for path in source:
        file = output / f'{path.stem}.npz'
        if file.exists():
            continue
        rollout = load(path)
        history, episode, period, split = probe_inputs(rollout)
        test = split == 'test'
        with frozen_brain(mixed, workers) as brain:
            hidden = extract(brain, history)
        with frozen_brain(am, workers) as brain:
            embedding = extract(brain, history, embeddings=True)
        combined = np.concatenate([hidden, embedding], axis=1)
        matrix = (history, hidden, embedding, combined)
        results = [[fit_probe(values, rollout[f'{target}_label_b'][episode], split) for values in matrix]
                   for target in TARGETS]
        write_npz(file, probe=np.array(PROBES), target=np.array(TARGETS),
                  dimensions=np.array([values.shape[1] for values in matrix]),
                  episode_id=rollout['episode_id'][episode[test]],
                  demand_path_id=rollout['demand_path_id'][episode[test]], time_step=period[test],
                  label_b=np.stack([rollout[f'{t}_label_b'][episode[test]] for t in TARGETS]),
                  probability_b=np.array([[item[0] for item in row] for row in results]),
                  validation_log_loss=np.array([[item[1] for item in row] for row in results]),
                  penalty_candidates=np.array(PENALTIES))
        print(f'Frozen representation probes · {path.stem}', flush=True)
