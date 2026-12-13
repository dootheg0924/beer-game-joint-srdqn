"""Batched frozen evaluation using the tested RQ1 logistics stepper."""
import numpy as np

from beer_game.experiments.partner_diagnostics.simulation import Rules, Simulation, sterman_flags
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

from .replay import targets_from_observations


def evaluate(brain, demand, capture=False):
    rules = Rules(brain.config)
    n_paths, horizon = demand.shape
    combinations = np.repeat(COMBINATIONS, n_paths)
    case_demand = np.tile(demand.T, (1, len(COMBINATIONS)))
    n = len(combinations)
    events = rules.lead_events(horizon, np.full(n, brain.config.seed))
    sim = Simulation.start(rules, case_demand, events, sterman_flags(combinations))
    costs = np.zeros((4, n))
    operations = np.zeros((5, n))
    predictions = []
    observations = [sim.history[:, -1].copy()] if capture and brain.auxiliary else None

    def policy(history):
        if observations is None:
            return brain.action_scores(history).argmax(axis=1)
        scores, prediction = brain.frozen_outputs(history)
        predictions.append(prediction)
        return scores.argmax(axis=1)

    for _ in range(horizon):
        period = sim.step(policy)
        costs += period.cost
        if capture:
            q = period.order[WAREHOUSE]
            il = sim.il[WAREHOUSE]
            operations += np.stack((np.maximum(0, il), np.maximum(0, -il), q, q ** 2, period.receipt[WAREHOUSE]))
        if observations is not None:
            observations.append(sim.history[:, -1].copy())
    result = {'stage_cost': costs.T / horizon, 'cost': costs.sum(axis=0) / horizon,
              'partners': combinations, 'path_id': np.tile(np.arange(n_paths), len(COMBINATIONS))}
    if capture:
        result['operations'] = operations.T / horizon
    if observations is not None:
        target, mask = targets_from_observations(np.stack(observations, axis=1))
        mean, scale = brain.session.run([brain.mean, brain.scale])
        result.update(prediction=np.stack(predictions, axis=1), target=target, mask=mask,
                      normalizer_mean=mean, normalizer_scale=scale)
    if not all(np.isfinite(a).all() for a in result.values() if np.issubdtype(a.dtype, np.number)):
        raise FloatingPointError('Non-finite frozen evaluation')
    return result
