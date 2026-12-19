"""Common and on-policy frozen probes, latent capacity and gradient alignment."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from beer_game.experiments.calibration.data import inputs
from beer_game.experiments.demand import file_hash
from beer_game.experiments.local_supply_auxiliary.model import tf
from beer_game.experiments.partner_diagnostics.data import write_csv, write_json

from .evaluate import validation
from .frozen import read, restore
from .probe_data import build
from .targets import TARGETS, receipt_targets


ALPHAS = (.1, 1., 10., 100.)
LABELS = (*(f's{i}' for i in range(1, 9)), 'near', 'far', 'total', 's1_positive')
GRADIENT_BATCHES = 24
GRADIENT_SEED = 2026123017


def panels(history, receipts):
    steps, mask = receipt_targets(receipts, TARGETS['step8'])
    complete = mask.all(axis=1)
    steps = steps[:, complete].reshape(-1, 8)
    targets = np.column_stack((steps, steps[:, :4].sum(axis=1), steps[:, 4:].sum(axis=1),
                               steps.sum(axis=1), steps[:, 0] > 0))
    return history[:, :receipts.shape[1]][:, complete].reshape(-1, *history.shape[-2:]), targets


def standardized(values):
    mean = values.mean(axis=0, dtype=np.float64)
    scale = values.std(axis=0, dtype=np.float64)
    return mean, np.where(scale < 1e-6, 1., scale)


def fit_probe(train_x, train_y, val_x, val_y):
    center, scale = standardized(train_x)
    target_center, target_scale = standardized(train_y)
    x = (train_x - center) / scale
    y = (train_y - target_center) / target_scale
    cross = x.T @ y
    gram = x.T @ x
    validation = (val_x - center) / scale
    truth = (val_y - target_center) / target_scale
    choices = []
    for alpha in ALPHAS:
        weights = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), cross)
        choices.append((float(np.mean((truth - validation @ weights) ** 2)), alpha, weights))
    loss, alpha, weights = min(choices, key=lambda row: (row[0], row[1]))

    def apply(features):
        return ((features - center) / scale @ weights) * target_scale + target_center

    return apply, target_scale, alpha, loss


def scores(targets, prediction, scale):
    residual = prediction - targets
    squared = (residual ** 2).sum(axis=0)
    denominator = ((targets - targets.mean(axis=0)) ** 2).sum(axis=0)
    return [{
        'target': name, 'rows': len(targets), 'mae': float(np.mean(np.abs(residual[:, j]))),
        'nrmse': float(np.sqrt(squared[j] / len(targets)) / scale[j]),
        'r2': float(1. - squared[j] / denominator[j]) if denominator[j] else None,
    } for j, name in enumerate(LABELS)]


def features(brain, histories):
    if not brain.variant.latent:
        return histories.reshape(len(histories), -1)
    latent = brain.session.make_callable(brain.embedding, [brain.stateInput])
    return np.concatenate([latent(histories[j:j + 4096]) for j in range(0, len(histories), 4096)])


def utilization(values):
    covariance = np.cov(values, rowvar=False)
    eig = np.maximum(0, np.linalg.eigvalsh(covariance))[::-1]
    mass = eig[eig > 0] / eig.sum() if eig.sum() else np.empty(0)
    std = values.std(axis=0, dtype=np.float64)
    correlation = np.corrcoef(values[:, std > 1e-6], rowvar=False) if (std > 1e-6).sum() > 1 else None
    upper = np.abs(correlation[np.triu_indices(len(correlation), k=1)]) if correlation is not None else []
    return {
        'dimension': values.shape[1], 'covariance_eigenvalues': eig.tolist(),
        'effective_rank': float(np.exp(-(mass * np.log(mass)).sum())) if len(mass) else 0.,
        'variance': (std ** 2).tolist(), 'inactive_relu_units': int((values.max(axis=0) <= 1e-8).sum()),
        'nearly_constant_units': int((std <= 1e-6).sum()),
        'mean_abs_correlation_active_units': float(np.mean(upper)) if len(upper) else None,
    }


def direct_common(brain, evaluation):
    if not brain.auxiliary:
        return []
    history, y = evaluation
    predictions = np.concatenate([
        brain.frozen_outputs(history[j:j + 4096])[1] for j in range(0, len(history), 4096)
    ])
    _, scale = brain.session.run([brain.mean, brain.scale])
    rows = []
    for i, (first, last) in enumerate(brain.variant.windows):
        error = predictions[:, i] - y[:, first - 1:last].sum(axis=1)
        rows.append({'target': f'{first}-{last}', 'rows': len(error),
                     'nrmse': float(np.sqrt(np.mean(error ** 2)) / scale[i]), 'normalizer_scale': float(scale[i])})
    if brain.variant.target not in ('near', 'far'):
        total = predictions[:, -1] if brain.variant.target == 'cumulative8' else predictions.sum(axis=1)
        error = total - y[:, LABELS.index('total')]
        rows.append({'target': 'direct_total', 'rows': len(error), 'nrmse': None,
                     'normalizer_scale': None, 'mae': float(np.mean(np.abs(error)))})
    return rows


def replay_panel(archive):
    lanes = np.flatnonzero(archive['behavior'] == 'R')
    periods = archive['receipts'].shape[1]
    rng = np.random.default_rng(GRADIENT_SEED)
    # Same fully labelled support for every target's encoder gradient diagnostic.
    rows = rng.choice(len(lanes) * (periods - 8), size=GRADIENT_BATCHES * 64, replace=False)
    lane, t = lanes[rows // (periods - 8)], rows % (periods - 8)
    return lane, t


def gradient_rows(brain, archive, indices):
    if not brain.variant.latent:
        return []
    lane, t = indices
    actions = archive['action_index'][lane, t]
    if (actions < 0).any():
        raise ValueError('Gradient panel requires valid action indices')
    current = archive['history'][lane, t]
    future = archive['history'][lane, t + 1]
    reward = archive['reward'][lane, t]
    action = np.eye(brain.config.actionListLen, dtype=np.float32)[actions]
    terminal = t == archive['receipts'].shape[1] - 1
    arguments = [brain.stateInput, brain.target_input, brain.actionInput, brain.reward_input, brain.terminal_input]
    data = [current, future, action, reward, terminal]
    if brain.auxiliary:
        targets, mask = receipt_targets(archive['receipts'], brain.variant.windows)
        data.extend([targets[lane, t], mask[t]])
        arguments.extend([brain.supply_input, brain.supply_mask])
    variables = brain.encoder['Q']
    with brain.session.graph.as_default():
        td, aux = [tf.gradients(loss, variables, unconnected_gradients='zero')
                   for loss in (brain.cost, brain.aux_loss)]
    measure = brain.session.make_callable([td, aux], arguments)
    groups = {'encoder': range(len(variables)), **{
        layer: [i for i, v in enumerate(variables) if f'/{layer}/' in v.name]
        for layer in ('hidden', 'embedding')
    }}
    outcomes = []
    for batch in range(GRADIENT_BATCHES):
        selection = slice(batch * 64, (batch + 1) * 64)
        first, second = measure(*(array[selection] for array in data))
        for layer, indices in groups.items():
            a = np.concatenate([first[i].ravel() for i in indices]).astype(np.float64)
            b = np.concatenate([second[i].ravel() for i in indices]).astype(np.float64)
            m, n = float(np.linalg.norm(a)), float(np.linalg.norm(b))
            weighted = brain.config.aux_weight * n
            outcomes.append({'batch': batch, 'layer': layer, 'td_norm': m, 'aux_norm': n,
                             'weighted_aux_norm': weighted, 'weighted_to_td': weighted / m if m else None,
                             'cosine': float(np.dot(a, b) / (m * n)) if m and n else None})
    return outcomes


def summarize_gradients(rows):
    keys = ('td_norm', 'aux_norm', 'weighted_aux_norm', 'weighted_to_td', 'cosine')
    groups = {}
    for row in rows:
        key = row['model'], row['seed'], row['checkpoint_episode'], row['layer']
        groups.setdefault(key, []).append(row)
    result = []
    for (name, seed, checkpoint, layer), batch in groups.items():
        values = {key: [p[key] for p in batch if p[key] is not None] for key in keys}
        cosine = values['cosine']
        result.append({'model': name, 'seed': seed, 'checkpoint_episode': checkpoint, 'layer': layer,
                       **{key: float(np.mean(array)) if array else None for key, array in values.items()},
                       'n_batches': len(batch), 'cosine_defined_batches': len(cosine),
                       'fraction_conflict': float(np.mean(np.asarray(cosine) < 0)) if cosine else None})
    return result


def analyze(root, data_dir, output):
    manifest_path = build(root, data_dir)
    names = ('train', 'validation', 'evaluation')
    panel = {}
    for key in names:
        with np.load(manifest_path.parent / f'{key}.npz', allow_pickle=False) as archive:
            panel[key] = dict(archive)
    prepared = {key: panels(panel[key]['history'], panel[key]['receipts']) for key in names}
    shared_indices = replay_panel(panel['train'])
    probe_rows, spectrum, gradients, direct_rows, onpolicy_decoder = [], [], [], [], []
    _, paths, _ = inputs('basic', root / 'datasets', data_dir)
    runs = sorted((root / 'full' / 'basic').glob('*/s*/summary.json'))
    if not runs:
        raise ValueError('Expected trained Basic checkpoints')
    for summary in runs:
        run = summary.parent
        name, seed = run.parent.name, int(run.name[1:])
        if name == 'mixed' and any(p['model'] == 'history' for p in probe_rows):
            continue
        info = read(summary)
        with restore(run, checkpoint='best') as (config, brain):
            label = {'model': name if brain.variant.latent else 'history', 'seed': seed,
                     'checkpoint_episode': info['best_episode']}
            x = {key: features(brain, prepared[key][0]) for key in names}
            y = {key: prepared[key][1] for key in names}
            predicts, scale, alpha, norm_loss = fit_probe(x['train'], y['train'], x['validation'], y['validation'])
            probe_rows.extend({**label, 'distribution': 'shared', 'alpha': alpha,
                               'probe_validation_mse': norm_loss, **row}
                              for row in scores(y['evaluation'], predicts(x['evaluation']), scale))
            if brain.variant.latent:
                spectrum.append({**label, **utilization(x['evaluation'])})
            direct_rows.extend({**label, **row} for row in direct_common(brain, prepared['evaluation']))
            trace = validation(config, paths, brain, trace=True)
            mask = trace['partners'] != 'RRR'
            if brain.auxiliary:
                observed, valid = receipt_targets(trace['receipts'][mask], brain.variant.windows)
                for j, (first, last) in enumerate(brain.variant.windows):
                    onpolicy_decoder.append({
                        **label, 'target': f'{first}-{last}', 'valid_per_episode': int(valid[:, j].sum()),
                        'episodes': int(mask.sum()),
                        'actual_mean': float(observed[:, valid[:, j], j].mean()),
                        'predicted_mean': float(trace[f'predicted_{j}'][mask].mean()),
                        'rmse': float(np.sqrt(np.mean(trace[f'rmse_{j}'][mask] ** 2))),
                        'nrmse': float(np.sqrt(np.mean(trace[f'nrmse_{j}'][mask] ** 2))),
                    })
            on_x, on_y = panels(trace['history'][mask], trace['receipts'][mask])
            on_prediction = predicts(features(brain, on_x))
            probe_rows.extend({**label, 'distribution': 'on_policy', 'alpha': alpha,
                               'probe_validation_mse': norm_loss, **row}
                              for row in scores(on_y, on_prediction, scale))
        with restore(run, checkpoint='last') as (_, brain):
            gradients.extend({'model': name, 'seed': seed, 'checkpoint_episode': info['episode'], **row}
                             for row in gradient_rows(brain, panel['train'], shared_indices))
    # Ensure the untransformed history reference exists even when Mixed/s4 was reused.
    if not any(row['model'] == 'history' for row in probe_rows):
        raw = {key: (value[0].reshape(len(value[0]), -1), value[1]) for key, value in prepared.items()}
        predicts, scale, alpha, norm_loss = fit_probe(*raw['train'], *raw['validation'])
        probe_rows.extend({'model': 'history', 'seed': None, 'checkpoint_episode': None,
                           'distribution': 'shared', 'alpha': alpha, 'probe_validation_mse': norm_loss, **row}
                          for row in scores(raw['evaluation'][1], predicts(raw['evaluation'][0]), scale))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'linear_probes.csv', probe_rows)
    if direct_rows:
        for row in direct_rows:
            row.setdefault('mae', None)
        write_csv(output / 'common_decoder.csv', direct_rows)
    if onpolicy_decoder:
        write_csv(output / 'onpolicy_decoder.csv', onpolicy_decoder)
    if gradients:
        write_csv(output / 'gradient_batches.csv', gradients)
        write_csv(output / 'gradient_summary.csv', summarize_gradients(gradients))
    write_json(output / 'utilization.json', spectrum)
    write_json(output / 'probe_manifest.json', {
        **read(manifest_path), 'ridge_grid': ALPHAS, 'gradient_seed': GRADIENT_SEED,
        'gradient_batches': GRADIENT_BATCHES, 'gradient_batch_size': 64,
        'gradient_checkpoint': 'last', 'probe_checkpoint': 'best',
        'analysis_sha256': file_hash(Path(__file__)),
    })


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('logs/phase3'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('results/phase3'))
    args = parser.parse_args()
    analyze(args.root, args.data_dir, args.output)
