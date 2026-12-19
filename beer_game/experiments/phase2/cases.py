"""Literature case parameters and their mapping to the legacy simulator."""
from argparse import Namespace
from dataclasses import dataclass, replace

from beer_game.experiments.local_supply_auxiliary.train import COMMON, settings
from beer_game.simulator.config import update_config
from beer_game.simulator.layout import STAGES, WAREHOUSE


POLICIES = {'B': 'bs', 'S': 'Strm', 'R': 'rnd', 'L': 'srdqn'}


@dataclass(frozen=True)
class Case:
    demand: str
    adjustment: int
    holding: tuple[float, ...]
    shortage: tuple[float, ...]
    base_stock: tuple[int, ...]
    inventory: int
    pipeline: int
    shipment_lead: tuple[int, ...] = (2, 2, 2, 1)
    information_lead: tuple[int, ...] = (2, 2, 2, 2)
    direct_max: int | None = None
    current_receipt: bool = False


CASES = {
    'basic': Case('basic', 2, (2, 2, 2, 2), (2, 0, 0, 0), (8, 8, 0, 0), 0, 0, (2, 2, 2, 2)),
    'normal': Case('normal', 5, (1, .75, .5, .25), (10, 0, 0, 0), (48, 43, 41, 30), 10, 10),
    'uniform': Case('uniform', 8, (.5,) * 4, (1,) * 4, (19, 20, 20, 14), 12, 4),
    'classic': Case('classic', 8, (.5,) * 4, (1,) * 4, (32, 32, 32, 24), 12, 4),
}
PRIMARY = tuple(CASES)
CASES['uniform_direct'] = replace(CASES['uniform'], direct_max=20)
CASES['basic_current_receipt'] = replace(CASES['basic'], current_receipt=True)


def simulator_config(case_id, *, method='mixed', seed=4, protocol=COMMON,
                     role=WAREHOUSE, policies=('B',) * 4, output=None):
    case = CASES[case_id]
    original = settings(method, seed, .1, protocol['schedule'], protocol)['simulator']
    config = Namespace(**original)
    config.case_id = case_id
    config.fixedAction = case.direct_max is not None
    config.actionMax = case.direct_max or 0
    config.actionLow, config.actionUp = -case.adjustment, case.adjustment
    config.if_use_AS_t_plus_1 = case.current_receipt
    config.demandDistribution = {'normal': 1, 'classic': 2}.get(case.demand, 0)
    config.demandLow, config.demandUp = 0, 3 if case.demand == 'basic' else 9
    config.demandMu, config.demandSigma = 10, 2
    config.f_init = list(case.base_stock)
    for i, (holding, shortage, target, information, shipment) in enumerate(zip(
        case.holding, case.shortage, case.base_stock, case.information_lead, case.shipment_lead, strict=True
    ), 1):
        for name, value in (
            ('ch', holding), ('cp', shortage), ('f', target), ('leadRecOrder', information),
            ('leadRecItem', shipment), ('ILInit', case.inventory), ('AOInit', case.pipeline),
            ('ASInit', case.pipeline),
        ):
            setattr(config, f'{name}{i}', value)
    config = update_config(config)
    config.agentTypes = [POLICIES[label] for label in policies]
    config.MultiAgentRun = [i == role for i in range(len(STAGES))]
    if output is not None:
        config.model_dir = str(output.resolve())
    return config
