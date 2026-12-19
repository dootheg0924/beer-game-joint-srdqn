"""Window and latent-size adapters for the existing SRDQN optimizer and logistics."""
import numpy as np

from beer_game.experiments.local_supply_auxiliary.model import SupplyDQN, tf
from beer_game.experiments.phase2.scalar import BenchmarkAgent, BenchmarkGame
from beer_game.models.agent_model import AgentModelDQN

from .targets import WindowBackfill, WindowReplay, variant


class PredictiveDQN(SupplyDQN):
    def __init__(self, number, config):
        self.variant = variant(config.predictive_variant)
        config.warehouse_model = self.variant.method
        super().__init__(number, config)
        dimensions = len(self.variant.windows)
        if self.auxiliary:
            self.replayMemory = WindowReplay(
                config.maxReplayMem, (config.multPerdInpt, config.stateDim),
                config.actionListLen, dimensions,
            )
            self.backfill = WindowBackfill(self.variant.windows)
        self.normalizer_samples = np.zeros(dimensions, dtype=np.int64)
        self.valid_samples = np.zeros(dimensions, dtype=np.int64)
        self.loss_window = np.zeros(4)

    def qInput(self, graph_name):
        if self.variant.latent in (0, 16):
            return super().qInput(graph_name)
        history = (self.stateInputFlat if graph_name == 'Q' else
                   tf.reshape(self.target_input, [-1, self.inputSize]))
        scope = f'{graph_name}_supply_encoder'
        with tf.variable_scope(scope):
            hidden = AgentModelDQN.dense(history, 32, 'hidden', tf.nn.relu)
            latent = AgentModelDQN.dense(hidden, self.variant.latent, 'embedding', tf.nn.relu)
        self.encoder[graph_name] = tf.trainable_variables(scope=scope)
        if graph_name == 'Q':
            self.embedding = latent
        return tf.concat([history, latent], axis=1), self.inputSize + self.variant.latent

    def supply_loss(self):
        dimensions = len(self.variant.windows)
        if dimensions == 2:
            return super().supply_loss()
        with tf.variable_scope('local_supply'):
            hidden = AgentModelDQN.dense(self.embedding, 16, 'decoder', tf.nn.relu)
            prediction = AgentModelDQN.dense(hidden, dimensions, 'output')
            self.mean = tf.get_variable('mean', initializer=np.zeros(dimensions, np.float32), trainable=False)
            self.scale = tf.get_variable('scale', initializer=np.ones(dimensions, np.float32), trainable=False)
            self.normalizer_input = tf.placeholder(tf.float32, shape=(2, dimensions))
            self.assign_normalizer = self.mean.assign(self.normalizer_input[0]), self.scale.assign(self.normalizer_input[1])
            self.supply_input = tf.placeholder(tf.float32, [None, dimensions])
            self.supply_mask = tf.placeholder(tf.bool, [None, dimensions])
            self.prediction = prediction * self.scale + self.mean
            target = (self.supply_input - self.mean) / self.scale
            squared = tf.where(self.supply_mask, tf.square(target - prediction), tf.zeros_like(prediction))
            count = tf.reduce_sum(tf.cast(self.supply_mask, tf.float32), axis=0)
            return tf.reduce_mean(tf.reduce_sum(squared, axis=0) / tf.maximum(1., count), name='masked_mse')

    def fit_normalizer(self):
        replay = self.replayMemory
        mask = replay.mask[:len(replay)]
        values = [replay.target[:len(replay), j][column] for j, column in enumerate(mask.T)]
        self.normalizer_samples = mask.sum(axis=0)
        means = [value.mean(dtype=np.float64) if value.size else 0. for value in values]
        scales = np.array([value.std(dtype=np.float64) if value.size else 1. for value in values])
        scales[scales < 1e-6] = 1.
        self.session.run(self.assign_normalizer, {self.normalizer_input: [means, scales]})
        self.normalizer_fitted = True

    def trainQNetwork(self):
        if self.auxiliary and not self.normalizer_fitted:
            self.fit_normalizer()
        batch = self.replayMemory.batch(self.sampler, self.config.batchSize)
        _, td, auxiliary, rate = self.update(*batch)
        if self.auxiliary:
            self.valid_samples += batch[-1].sum(axis=0)
        self.loss_window += (1, td, auxiliary, rate)
        if self.timeStep % self.config.dnnUpCnt == 0:
            self.copyTargetQNetwork()
            self.syncs += 1


class PredictiveGame(BenchmarkGame):
    def createAgent(self):
        config = self.config
        return [
            BenchmarkAgent(i, config.ILInit[i], config.AOInit, config.ASInit[i], config.c_h[i],
                           config.c_p[i], config.eta[i], policy, config, brain_factory=PredictiveDQN)
            for i, policy in enumerate(config.agentTypes)
        ]
