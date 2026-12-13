"""Immediate TD replay with bounded, episode-local receipt backfill."""
from collections import deque

import numpy as np

WINDOWS = ((1, 4), (5, 8))
RECEIPT = 3


class Replay:
    def __init__(self, capacity, history, actions, auxiliary):
        self.capacity = capacity
        self.total = 0
        self.state = np.empty((capacity, *history), dtype=np.float32)
        self.next_state = np.empty_like(self.state)
        self.action = np.empty((capacity, actions), dtype=np.float32)
        self.reward = np.empty(capacity, dtype=np.float64)
        self.terminal = np.empty(capacity, dtype=bool)
        self.target = np.zeros((capacity, 2), dtype=np.float32) if auxiliary else None
        self.mask = np.zeros((capacity, 2), dtype=bool) if auxiliary else None

    def __len__(self):
        return min(self.total, self.capacity)

    def __getitem__(self, index):
        """Legacy Game.distTotReward reads and writes transition field 2."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = (self.total - len(self) + index) % self.capacity
        reward = self.reward[row:row + 1]
        return RewardField(reward)

    def append(self, state, action, reward, next_state, terminal):
        i = self.total % self.capacity
        self.state[i], self.action[i], self.reward[i] = state, action, reward
        self.next_state[i], self.terminal[i] = next_state, terminal
        if self.target is not None:
            self.target[i] = 0
            self.mask[i] = False
        self.total += 1

    def batch(self, rng, size):
        i = (np.fromiter(rng.sample(range(len(self)), size), dtype=np.intp, count=size)
             + self.total - len(self)) % self.capacity
        core = self.state[i], self.next_state[i], self.action[i], self.reward[i], self.terminal[i]
        if self.target is None:
            return core
        return (*core, self.target[i], self.mask[i])

    def arrays(self):
        return {name: array[:len(self)] for name, array in vars(self).items() if isinstance(array, np.ndarray)}

    def restore(self, arrays, total):
        self.total = total
        for name, view in self.arrays().items():
            view[:] = arrays[name]


class RewardField:
    """A mutable one-field view implementing the simulator's replay reward interface."""
    def __init__(self, reward):
        self.reward = reward

    def __getitem__(self, field):
        if field != 2:
            raise IndexError(field)
        return self.reward[0]

    def __setitem__(self, field, value):
        if field != 2:
            raise IndexError(field)
        self.reward[0] = value


class ReceiptBackfill:
    def __init__(self):
        self.recent = deque(maxlen=4)
        self.period = 0

    def observe(self, replay, observation, terminal):
        """The next observation after period s contains AS[s], including at terminal."""
        self.recent.append(observation[RECEIPT])
        if self.period >= WINDOWS[0][1]:
            total = sum(self.recent)
            for head, (_, delay) in enumerate(WINDOWS):
                if self.period >= delay and len(replay) > delay:
                    index = (replay.total - 1 - delay) % replay.capacity
                    replay.target[index, head] = total
                    replay.mask[index, head] = True
        if terminal:
            self.recent.clear()
            self.period = 0
        else:
            self.period += 1


def targets_from_observations(observations):
    """Rows 0…T are local decision observations including the terminal next observation."""
    receipts = observations[:, 1:, RECEIPT]
    n, horizon = receipts.shape
    result = np.zeros((n, horizon, 2), dtype=np.float32)
    mask = np.zeros((horizon, 2), dtype=bool)
    cumulative = np.pad(receipts.cumsum(axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    for head, (first, last) in enumerate(WINDOWS):
        size = horizon - last
        if size > 0:
            result[:, :size, head] = cumulative[:, last + 1:] - cumulative[:, first:first + size]
            mask[:size, head] = True
    return result, mask
