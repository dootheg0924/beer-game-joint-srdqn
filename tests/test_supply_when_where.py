import unittest
from importlib.util import find_spec

import numpy as np

from beer_game.experiments.partner_diagnostics.simulation import Rules, simulator_config
from beer_game.experiments.supply_when_where.rollout import SCENARIOS, Scenario, collect, provenance_time
from beer_game.simulator.layout import COMBINATIONS, WAREHOUSE


class LocalPolicy:
    auxiliary = True
    config = simulator_config(23, 100)

    def frozen_outputs(self, history):
        # The controlled action uses only its local AO history.
        assert history.shape[1:] == (10, 5)
        index = (history[:, -1, 4] % 5).astype(int)
        scores = np.eye(5)[index]
        return scores, history[:, -1, [2, 3]]


class SupplySwitchingTest(unittest.TestCase):
    def test_switch_updates_only_partner_order_airtime_and_preserves_receipts(self):
        demand = np.random.default_rng(19).integers(0, 3, size=(3, 100))
        brain = LocalPolicy()
        static, switched, matched, opening = collect(brain, demand)
        rule = Rules(brain.config)
        np.testing.assert_array_equal(switched['opening_il'][:, 50], opening.il.T)
        np.testing.assert_array_equal(switched['opening_oo'][:, 50], opening.oo.T)
        for name in ('order', 'receipt', 'shipment', 'opening_il', 'opening_oo', 'adjustment', 'cost'):
            np.testing.assert_array_equal(switched[name][:, :50], static[name][matched, :50])
        np.testing.assert_array_equal(switched['observation'][:, 50], static['observation'][matched, 50])
        np.testing.assert_array_equal(switched['receipt'][:, 50], opening.shipments[0].T)
        np.testing.assert_array_equal(switched['prediction'][:, :51], static['prediction'][matched, :51])
        changed = set()
        for i, scenario in enumerate(SCENARIOS):
            rows = slice(i * 3, (i + 1) * 3)
            k = scenario.stage
            il, oo = [switched[key][rows, 50, k] for key in ('opening_il', 'opening_oo')]
            ao = switched['arrival_order'][rows, 50, k]
            if scenario.terminal[scenario.letter] == 'B':
                expected = np.ceil(rule.target[k] - (il + oo - ao) - .5)
            else:
                expected = np.rint(ao + rule.config.alpha_b[k] * (il - rule.sterman_il[k])
                                   + rule.config.betta_b[k] * (oo - rule.sterman_oo[k]))
            actual = switched['order'][rows, 50, k]
            np.testing.assert_array_equal(actual, np.clip(expected, 0, rule.max_fixed_order))
            if np.any(actual != static['order'][matched[rows], 50, k]):
                changed.add((scenario.target, scenario.direction))
        self.assertEqual(len(changed), 4)

    def test_no_switch_is_exact_and_prediction_window_crosses_logged_period(self):
        demand = np.random.default_rng(83).integers(0, 3, size=(2, 100))
        cases = tuple(Scenario(c, c, 'distributor', 2, 1) for c in COMBINATIONS)
        static, placebo, *_ = collect(LocalPolicy(), demand, scenarios=cases)
        for key in static:
            np.testing.assert_array_equal(static[key], placebo[key])
        origins = provenance_time(100)
        np.testing.assert_array_equal(origins['target_start'][47], [48, 52])
        np.testing.assert_array_equal(origins['target_end'][47], [51, 55])
        np.testing.assert_array_equal(static['target'][:, 47, 0],
                                      static['receipt'][:, 48:52, WAREHOUSE].sum(axis=1))
        np.testing.assert_array_equal(static['target'][:, 47, 1],
                                      static['receipt'][:, 52:56, WAREHOUSE].sum(axis=1))
        np.testing.assert_array_equal(static['mask'].sum(axis=0), [96, 92])

    @unittest.skipUnless(find_spec('scipy'), 'install the diagnostics dependencies for summary tests')
    def test_absolute_and_incremental_switching_costs_are_distinct(self):
        from beer_game.experiments.supply_when_where.operations import DAILY
        from beer_game.experiments.supply_when_where.switching import summarize_post

        static = np.zeros((4, 5, 16, 100, len(DAILY)))
        static[1, ..., :2] = 30
        static[2, ..., :2] = 25
        switched = static.copy()
        switched[1, ..., 50:, :2] += 4
        switched[2, ..., 50:, :2] += 7
        rows = summarize_post(switched, static)[2]
        matching = {r['measure']: r for r in rows if r['level'] == 'distributor' and r['seed'] == 'all'
                    and r['method'] == 'supply_joint' and r['reference'] == 'supply_matched'}
        self.assertEqual(matching['switch']['cost'], -2)
        self.assertEqual(matching['incremental']['cost'], 3)
        self.assertEqual(matching['incremental']['cumulative_cost'], 150)
        self.assertEqual(matching['incremental']['pre_cost'], 0)
