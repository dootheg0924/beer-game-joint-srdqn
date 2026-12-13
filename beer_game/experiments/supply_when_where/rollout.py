"""Paired static and switched traces from an exact shared opening snapshot."""
from dataclasses import dataclass

import numpy as np

from beer_game.experiments.local_supply_auxiliary.replay import WINDOWS, targets_from_observations
from beer_game.experiments.partner_diagnostics.simulation import FEATURES, Rules, Simulation, sterman_flags
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE

SWITCH_AT = 50
TRACE_STAGES = ('opening_il', 'opening_oo', 'arrival_order', 'order', 'receipt',
                'shipment', 'closing_il', 'closing_oo', 'cost')


@dataclass(frozen=True)
class Scenario:
    initial: str
    terminal: str
    target: str
    stage: int
    letter: int

    @property
    def direction(self):
        return f'{self.initial[self.letter]}->{self.terminal[self.letter]}'

    @property
    def context(self):
        return self.initial[:self.letter] + self.initial[self.letter + 1:]

    @property
    def name(self):
        return f'{self.initial}->{self.terminal}'


SCENARIOS = tuple(
    Scenario(combo, combo[:letter] + ('S' if combo[letter] == 'B' else 'B') + combo[letter + 1:],
             target, stage, letter)
    for target, stage, letter in (('retailer', 0, 0), ('distributor', 2, 1)) for combo in COMBINATIONS
)


def new_trace(n, horizon, auxiliary):
    values = {name: np.empty((n, horizon, 4), np.float32) for name in TRACE_STAGES}
    values['observation'] = np.empty((n, horizon, len(FEATURES)), np.float32)
    values['adjustment'] = np.empty((n, horizon), np.int8)
    if auxiliary:
        values['prediction'] = np.empty((n, horizon, 2), np.float32)
    return values


def simulate(sim, end, trace, brain):
    while sim.time < end:
        t = sim.time
        trace['observation'][:, t] = sim.history[:, -1]
        trace['opening_il'][:, t] = sim.il.T
        trace['opening_oo'][:, t] = sim.oo.T

        def action(history):
            if brain.auxiliary:
                scores, prediction = brain.frozen_outputs(history)
                trace['prediction'][:, t] = prediction
            else:
                scores = brain.action_scores(history)
            index = scores.argmax(axis=1)
            trace['adjustment'][:, t] = sim.rules.adjustments[index]
            return index

        row = sim.step(action)
        for name in ('arrival_order', 'order', 'receipt', 'shipment', 'cost'):
            trace[name][:, t] = getattr(row, name).T
        trace['closing_il'][:, t] = sim.il.T
        trace['closing_oo'][:, t] = sim.oo.T


def switch_flags(sim, scenarios, n_paths):
    """Change only the specified stages. Inputs and pending logistics stay intact."""
    lanes = np.arange(len(scenarios) * n_paths)
    stages = np.repeat([scenario.stage for scenario in scenarios], n_paths)
    new_type = np.repeat([scenario.terminal[scenario.letter] == 'S' for scenario in scenarios], n_paths)
    sim.sterman[lanes, stages] = new_type


def finish(trace, sim):
    trace['terminal_observation'] = sim.history[:, -1].copy()
    trace['cumulative_cost'] = trace['cost'].cumsum(axis=1)
    if 'prediction' in trace:
        observations = np.concatenate([trace['observation'], trace['terminal_observation'][:, None]], axis=1)
        trace['target'], trace['mask'] = targets_from_observations(observations)
    return trace


def collect(brain, demand, at=SWITCH_AT, scenarios=SCENARIOS):
    n_paths, horizon = demand.shape
    if not 0 < at < horizon:
        raise ValueError('Switch time must be an interior opening period')
    rules = Rules(brain.config)
    static_combinations = np.repeat(COMBINATIONS, n_paths)
    case_demand = np.tile(demand.T, (1, len(COMBINATIONS)))
    events = rules.lead_events(horizon, np.full(len(static_combinations), brain.config.seed))
    static = Simulation.start(rules, case_demand, events, sterman_flags(static_combinations))
    baseline = new_trace(len(static.lanes), horizon, brain.auxiliary)
    simulate(static, at, baseline, brain)

    start = np.array([COMBINATIONS.index(row.initial) for row in scenarios])
    coupled = (start[:, None] * n_paths + np.arange(n_paths)).ravel()
    opening = static.snapshot(coupled)
    branch = Simulation(rules, case_demand[:, coupled], events[..., coupled], opening)
    pending_before = branch.snapshot(branch.lanes)
    switch_flags(branch, scenarios, n_paths)
    pending_after = branch.snapshot(branch.lanes)
    for field in ('il', 'oo', 'ao', 'shipments', 'history'):
        np.testing.assert_array_equal(getattr(opening, field), getattr(pending_before, field))
        np.testing.assert_array_equal(getattr(pending_before, field), getattr(pending_after, field))
    expected = sterman_flags(np.repeat([row.terminal for row in scenarios], n_paths))
    np.testing.assert_array_equal(pending_after.sterman, expected)

    intervention = new_trace(len(coupled), horizon, brain.auxiliary)
    for name, values in intervention.items():
        values[:, :at] = baseline[name][coupled, :at]
    simulate(static, horizon, baseline, brain)
    simulate(branch, horizon, intervention, brain)
    finish(baseline, static)
    finish(intervention, branch)

    # All physical periods and predictions strictly before the branch are common.
    for name in (*TRACE_STAGES, 'observation', 'adjustment'):
        np.testing.assert_array_equal(intervention[name][:, :at], baseline[name][coupled, :at])
    np.testing.assert_array_equal(intervention['observation'][:, at], baseline['observation'][coupled, at])
    np.testing.assert_array_equal(intervention['adjustment'][:, at], baseline['adjustment'][coupled, at])
    if brain.auxiliary:
        np.testing.assert_allclose(intervention['prediction'][:, :at + 1],
                                   baseline['prediction'][coupled, :at + 1], atol=2e-5, rtol=2e-6)
    return baseline, intervention, coupled, opening


def provenance_time(horizon):
    origin = np.arange(horizon)
    bounds = np.asarray(WINDOWS)
    return {'time_step': origin, 'target_start': origin[:, None] + bounds[None, :, 0],
            'target_end': origin[:, None] + bounds[None, :, 1]}
