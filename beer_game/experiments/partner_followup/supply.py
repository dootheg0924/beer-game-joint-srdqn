"""Check candidate auxiliary targets built from realized Warehouse observations."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from beer_game.experiments.partner_diagnostics.data import features, write_npz
from .shared import file_records, load, lock_run

WINDOWS = ((1, 2), (1, 4), (5, 8), (1, 8))
TARGETS = ('received_units', 'zero_receipt_with_open_orders')
METHODS = ('train_mean', 'current_row', 'history_10')
ALPHAS = (1., 100.)


def future_targets(observations, times, start, stop):
    periods = times[:, None] + np.arange(start, stop + 1)
    # AS[s] is first present in the observation at s+1. OO[s] is the opening OO.
    receipt = observations[:, periods + 1, 3]
    outstanding = observations[:, periods, 2]
    counts = ((receipt == 0) & (outstanding > 0)).sum(axis=-1)
    return np.stack([receipt.sum(axis=-1), counts], axis=-1)


def run_supply(prior, output):
    files = [prior / 'rollouts' / f'{behavior}.npz' for behavior in ('base_stock', 'mixed')]
    lock_run(output / 'manifest.json', {'prior': str(prior), 'inputs_sha256': file_records(files, prior),
                                       'windows': WINDOWS, 'ridge_alphas': ALPHAS})
    for file in files:
        destination = output / file.name
        if destination.exists():
            continue
        data = load(file)
        observations = data['observations']
        n_times = observations.shape[1] - max(end for _, end in WINDOWS) - 1
        times = np.arange(n_times)
        train, val, test = (data['split'] == name for name in ('train', 'validation', 'test'))
        indexes = (train, val, test)
        inputs = {m: [features(observations[mask, :n_times], length, 4 if i == 0 else 1)
                      for i, mask in enumerate(indexes)]
                  for m, length in zip(METHODS[1:], (1, 10), strict=True)}
        realized, forecasts, selection = [], [], []
        for start, stop in WINDOWS:
            y = future_targets(observations, times, start, stop)
            realized.append(y[test])
            train_y = y[train, ::4].reshape(-1, len(TARGETS))
            val_y = y[val].reshape(-1, len(TARGETS))
            mean = train_y.mean(axis=0)
            values = [np.broadcast_to(mean, y[test].shape)]
            chosen = [np.full(len(TARGETS), np.nan)]
            width = stop - start + 1
            for _, (train_x, val_x, test_x) in inputs.items():
                options, loss = [], []
                for alpha in ALPHAS:
                    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                    model.fit(train_x, train_y)
                    pred = model.predict(val_x)
                    pred[:, 0] = np.maximum(0, pred[:, 0])
                    pred[:, 1] = np.clip(pred[:, 1], 0, width)
                    loss.append(((pred - val_y) ** 2).mean(axis=0))
                    options.append(model)
                best = np.argmin(loss, axis=0)
                prediction = np.column_stack([options[i].predict(test_x)[:, k] for k, i in enumerate(best)])
                prediction[:, 0] = np.maximum(0, prediction[:, 0])
                prediction[:, 1] = np.clip(prediction[:, 1], 0, width)
                chosen.append(np.array(ALPHAS)[best])
                values.append(prediction.reshape(y[test].shape))
            forecasts.append(values)
            selection.append(chosen)
        write_npz(destination, behavior=np.array(file.stem), target=np.array(TARGETS), model=np.array(METHODS),
                  windows=np.array(WINDOWS), observed=np.array(realized), predicted=np.array(forecasts),
                  selected_alpha=np.array(selection), time_step=times,
                  episode_id=data['episode_id'][test], demand_path_id=data['demand_path_id'][test])
        print(f'Local supply-response forecast · {file.stem}', flush=True)
