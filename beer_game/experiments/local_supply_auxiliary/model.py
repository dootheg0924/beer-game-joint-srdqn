"""SRDQN extensions scoped to the local supply auxiliary campaign."""
import random

import numpy as np

from beer_game.models.agent_model import AgentModelDQN
from beer_game.models.srdqn import DQN, tf
from beer_game.simulator.game import clBeerGame
from beer_game.simulator.warehouse import WarehouseGame

from .replay import ReceiptBackfill, Replay

METHODS = ('mixed', 'supply_matched', 'supply_joint', 'supply_detached')
AUXILIARY = METHODS[2:]
LOSS_FIELDS = ('count', 'td', 'aux', 'learning_rate', 'near_valid', 'far_valid')


class SupplyDQN(DQN):
    def __init__(self, agent_num, config):
        self.method = config.warehouse_model
        self.auxiliary = self.method in AUXILIARY
        self.encoder = {}
        super().__init__(agent_num, config)
        self.replayMemory = Replay(config.maxReplayMem, (config.multPerdInpt, config.stateDim),
                                   config.actionListLen, self.auxiliary)
        self.sampler = random.Random(config.seed ^ 0x5A17)
        self.backfill = ReceiptBackfill() if self.auxiliary else None
        self.normalizer_fitted = False
        self.normalizer_samples = np.zeros(2, dtype=np.int64)
        self.valid_samples = np.zeros(2, dtype=np.int64)
        self.syncs = 0
        self.loss_window = np.zeros(len(LOSS_FIELDS))
        self.action_scores = self.session.make_callable(self.QValue, [self.stateInput])
        self.frozen_outputs = self.session.make_callable(
            [self.QValue, self.prediction] if self.auxiliary else [self.QValue], [self.stateInput])
        inputs = [self.stateInput, self.target_input, self.actionInput, self.reward_input, self.terminal_input]
        if self.auxiliary:
            inputs.extend([self.supply_input, self.supply_mask])
        self.update = self.session.make_callable(
            [self.trainStep, self.cost, self.aux_loss, self.learning_rate], inputs)

    def createInputs(self):
        super().createInputs()
        self.target_input = tf.placeholder(tf.float32, self.stateInput.shape, name='next_local_history')
        self.reward_input = tf.placeholder(tf.float64, shape=[None], name='scaled_reward')
        self.terminal_input = tf.placeholder(tf.bool, shape=[None], name='terminal')

    def qInput(self, graph_name):
        history = (self.stateInputFlat if graph_name == 'Q' else
                   tf.reshape(self.target_input, [-1, self.inputSize]))
        if self.method == 'mixed':
            return history, self.inputSize
        scope = f'{graph_name}_supply_encoder'
        with tf.variable_scope(scope):
            hidden = AgentModelDQN.dense(history, 32, 'hidden', tf.nn.relu)
            z = AgentModelDQN.dense(hidden, 16, 'embedding', tf.nn.relu)
        self.encoder[graph_name] = tf.trainable_variables(scope=scope)
        if graph_name == 'Q':
            self.embedding = z
        if self.method == 'supply_detached':
            z = tf.stop_gradient(z)
        return tf.concat([history, z], axis=1), self.inputSize + 16

    def copyTargetQNetworkFunc(self):
        ops = super().copyTargetQNetworkFunc()
        ops.extend(target.assign(online) for online, target in
                   zip(self.encoder.get('Q', []), self.encoder.get('TQ', []), strict=True))
        return ops

    def createTrainingMethod(self):
        self.actionInput = tf.placeholder(tf.float32, [None, self.config.actionListLen])
        boot = tf.cast(tf.reduce_max(self.QValueT, axis=1), tf.float64)
        y = tf.cast(self.reward_input + tf.cast(~self.terminal_input, tf.float64) * self.config.gamma * boot,
                    tf.float32)
        self.yInput = tf.placeholder_with_default(tf.stop_gradient(y), shape=[None])
        selected = tf.reduce_sum(self.QValue * self.actionInput, axis=1)
        self.cost = tf.reduce_mean(tf.square(self.yInput - selected), name='td_loss')
        self.aux_loss = self.supply_loss() if self.auxiliary else tf.constant(0., name='aux_loss')
        objective = self.cost + self.config.aux_weight * self.aux_loss
        with tf.name_scope('train'):
            self.learning_rate = tf.train.exponential_decay(
                self.config.lr0, self.global_step, self.config.decayStep, self.config.decayRate, staircase=True)
            self.trainStep = tf.train.AdamOptimizer(self.learning_rate, .9, .999, 1e-8).minimize(
                objective, global_step=self.global_step)

    def supply_loss(self):
        with tf.variable_scope('local_supply'):
            hidden = AgentModelDQN.dense(self.embedding, 16, 'decoder', tf.nn.relu)
            prediction = AgentModelDQN.dense(hidden, 2, 'output')
            self.mean = tf.get_variable('mean', initializer=np.zeros(2, np.float32), trainable=False)
            self.scale = tf.get_variable('scale', initializer=np.ones(2, np.float32), trainable=False)
            self.normalizer_input = tf.placeholder(tf.float32, shape=(2, 2))
            self.assign_normalizer = (self.mean.assign(self.normalizer_input[0]),
                                      self.scale.assign(self.normalizer_input[1]))
            self.supply_input = tf.placeholder(tf.float32, [None, 2])
            self.supply_mask = tf.placeholder(tf.bool, [None, 2])
            self.prediction = prediction * self.scale + self.mean
            target = (self.supply_input - self.mean) / self.scale
            squared = tf.where(self.supply_mask, tf.square(target - prediction), tf.zeros_like(prediction))
            count = tf.reduce_sum(tf.cast(self.supply_mask, tf.float32), axis=0)
            return tf.reduce_mean(tf.reduce_sum(squared, axis=0) / tf.maximum(1., count), name='masked_mse')

    def fit_normalizer(self):
        replay = self.replayMemory
        mask = replay.mask[:len(replay)]
        values = [replay.target[:len(replay), j][mask[:, j]] for j in range(2)]
        self.normalizer_samples = mask.sum(axis=0)
        means = [target.mean(dtype=np.float64) if target.size else 0. for target in values]
        scales = np.array([target.std(dtype=np.float64) if target.size else 1. for target in values])
        scales[scales < 1e-6] = 1.
        self.session.run(self.assign_normalizer, {self.normalizer_input: [means, scales]})
        self.normalizer_fitted = True

    def train(self, nextObservation, action, reward, terminal, playType):
        next_state = np.empty_like(self.currentState)
        next_state[:-1] = self.currentState[1:]
        next_state[-1] = nextObservation
        if playType == 'train':
            replay = self.replayMemory
            replay.append(self.currentState, action, reward, next_state, terminal)
            if self.backfill is not None:
                self.backfill.observe(replay, nextObservation, terminal)
            self.replaySize = len(replay)
            if self.replaySize >= self.config.minReplayMem:
                self.trainQNetwork()
                self.timeStep += 1
                if terminal:
                    self.epsilonReduce()
        self.currentState = next_state

    def trainQNetwork(self):
        if self.auxiliary and not self.normalizer_fitted:
            self.fit_normalizer()
        batch = self.replayMemory.batch(self.sampler, self.config.batchSize)
        _, td, auxiliary, rate = self.update(*batch)
        near, far = batch[-1].sum(axis=0) if self.auxiliary else (0, 0)
        self.valid_samples += (near, far)
        self.loss_window += (1, td, auxiliary, rate, near, far)
        if self.timeStep % self.config.dnnUpCnt == 0:
            self.copyTargetQNetwork()
            self.syncs += 1

    def getDNNAction(self, playType):
        if playType == 'train' and (self.rng.random() <= self.epsilon or
                                    self.replaySize < self.config.minReplayMem):
            index = self.rng.randrange(self.config.actionListLen)
        else:
            self.last_q_values = self.action_scores(self.currentState[None])[0]
            index = self.last_q_values.argmax()
        action = np.zeros(self.config.actionListLen, dtype=np.float32)
        action[index] = 1
        return action

    def parameter_counts(self):
        variables = self.session.graph.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)
        inference = sum(v.shape.num_elements() for v in variables if v.name.startswith(('Q-', 'Q_supply')))
        decoder = sum(v.shape.num_elements() for v in variables if v.name.startswith('local_supply/'))
        return {'inference_parameters': inference, 'decoder_parameters': decoder,
                'online_trainable_parameters': inference + decoder}


class SupplyGame(WarehouseGame):
    def createAgent(self):
        return clBeerGame.createAgent(self, brain_factory=SupplyDQN)
