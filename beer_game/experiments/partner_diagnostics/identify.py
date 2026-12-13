"""Experiment B models trained exclusively on flattened local histories."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import features, labels

MODELS = ('majority', 'logistic', 'forest')


def fit_predict(data, target, length, seed, stride, workers):
    observations = data['observations']
    n_periods = observations.shape[1]
    split = data['split']
    train, val, test = [split == name for name in ('train', 'validation', 'test')]
    y = labels(data['partner_combination'], target)
    x_train = features(observations[train], length, stride)
    y_train = np.repeat(y[train], len(range(0, n_periods, stride)))
    x_val = features(observations[val], length)
    y_val = np.repeat(y[val], n_periods)
    x_test = features(observations[test], length)

    majority = float(y_train.mean())
    # Resolve the tied training majority as B, with the empirical class prior as its score.
    probabilities = {'majority': np.full(len(x_test), majority)}
    validation = {'majority': [log_loss(y_val, np.full(len(y_val), majority), labels=[0, 1])]}
    hyperparameters = {'logistic': (.03, 1.), 'forest': (8, 16)}
    selected = {'majority': majority}
    for model, candidates in hyperparameters.items():
        best = np.inf
        losses = []
        for candidate in candidates:
            if model == 'logistic':
                estimator = make_pipeline(StandardScaler(), LogisticRegression(
                    C=candidate, max_iter=500, random_state=seed))
            else:
                estimator = RandomForestClassifier(
                    n_estimators=64, max_depth=candidate, min_samples_leaf=8,
                    random_state=seed, n_jobs=workers)
            estimator.fit(x_train, y_train)
            loss = log_loss(y_val, estimator.predict_proba(x_val)[:, 1], labels=[0, 1])
            losses.append(loss)
            if loss < best:
                best, selected[model] = loss, candidate
                fitted = estimator
        probabilities[model] = fitted.predict_proba(x_test)[:, 1]
        validation[model] = losses

    keep = ('episode_id', 'demand_path_id', 'seed', 'partner_combination', 'warehouse_behavior_policy', 'split')
    return {
        **{key: data[key][test] for key in keep},
        'target': np.array(target), 'history_length': np.array(length), 'model': np.array(MODELS),
        'probability_b': np.stack([probabilities[m] for m in MODELS]).reshape(len(MODELS), test.sum(), n_periods),
        'label_b': y[test], 'time_step': np.arange(n_periods),
        'snapshot_id': data['episode_id'][test, None] * n_periods + np.arange(n_periods),
        'validation_log_loss': np.array([validation['majority'] * 2, *[validation[m] for m in MODELS[1:]]]),
        'validation_candidates': np.array([[majority] * 2, *hyperparameters.values()]),
        'selected': np.array([selected[m] for m in MODELS]), 'random_state': np.array(seed),
    }
