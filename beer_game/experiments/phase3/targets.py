"""Causal receipt windows for replay backfill and independent frozen evaluation."""
from dataclasses import dataclass

import numpy as np

from beer_game.experiments.local_supply_auxiliary.replay import RECEIPT, Replay, WINDOWS


TARGETS = {
    'near': ((1, 4),),
    'far': ((5, 8),),
    'total': ((1, 8),),
    'nearfar': WINDOWS,
    'window4': tuple((j, j + 1) for j in range(1, 9, 2)),
    'step8': tuple((j, j) for j in range(1, 9)),
    'cumulative8': tuple((1, j) for j in range(1, 9)),
}


@dataclass(frozen=True)
class Variant:
    name: str
    method: str
    latent: int
    target: str | None = None

    @property
    def windows(self):
        return TARGETS[self.target] if self.target else ()


def variant(name):
    if name == 'mixed':
        return Variant(name, 'mixed', 0)
    stem, suffix = name.rsplit('-z', 1)
    latent = int(suffix)
    if latent not in (4, 8, 16, 32):
        raise ValueError(f'Unsupported representation size: {latent}')
    if stem == 'matched':
        return Variant(name, 'supply_matched', latent)
    mode, target = stem.split('-', 1)
    if mode not in ('joint', 'detached') or target not in TARGETS or mode == 'detached' and target != 'nearfar':
        raise ValueError(f'Unsupported variant: {name}')
    return Variant(name, 'supply_joint' if mode == 'joint' else 'supply_detached', latent, target)


PHASE_A = ('mixed', 'matched-z16', 'detached-nearfar-z16',
           *(f'joint-{key}-z16' for key in TARGETS))
PHASE_B = tuple(f'{key}-z{z}' for z in (4, 8, 32)
                for key in ('matched', 'joint-total', 'joint-nearfar', 'joint-step8'))


class WindowReplay(Replay):
    def __init__(self, capacity, history, actions, dimensions):
        super().__init__(capacity, history, actions, auxiliary=False)
        if dimensions:
            self.target = np.zeros((capacity, dimensions), dtype=np.float32)
            self.mask = np.zeros((capacity, dimensions), dtype=bool)


class WindowBackfill:
    def __init__(self, windows):
        first, self.delay = np.asarray(windows).T
        self.width = self.delay - first + 1
        self.prefix = np.zeros(max(self.delay) + 1)
        self.period = 0

    def observe(self, replay, observation, terminal):
        end = self.period + 1
        count = len(self.prefix)
        self.prefix[end % count] = self.prefix[self.period % count] + observation[RECEIPT]
        valid = (self.period >= self.delay) & (len(replay) > self.delay)
        heads = np.flatnonzero(valid)
        slots = (replay.total - 1 - self.delay[heads]) % replay.capacity
        replay.target[slots, heads] = self.prefix[end % count] - self.prefix[(end - self.width[heads]) % count]
        replay.mask[slots, heads] = True
        self.period = 0 if terminal else end
        if terminal:
            self.prefix[0] = 0


def receipt_targets(receipts, windows):
    """Receipts have shape [trajectories, periods]; row t forecasts strictly after t."""
    lanes, horizon = receipts.shape
    target = np.zeros((lanes, horizon, len(windows)), dtype=np.float32)
    mask = np.zeros((horizon, len(windows)), dtype=bool)
    prefix = np.pad(receipts.cumsum(axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    for j, (first, last) in enumerate(windows):
        available = horizon - last
        if available > 0:
            target[:, :available, j] = prefix[:, last + 1:] - prefix[:, first:first + available]
            mask[:available, j] = True
    return target, mask
