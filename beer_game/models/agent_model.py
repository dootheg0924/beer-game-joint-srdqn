"""SRDQN with representations of the Warehouse's adjacent partners."""
import numpy as np

from .srdqn import DQN, tf


class AgentModelDQN(DQN):
    def __init__(self, agent_num, config):
        self.encoder_variables = {}
        self.online_embeddings = []
        self.reconstruct = config.warehouse_model == 'am'
        self.normalizer_fitted = False
        self.partner_targets = None
        super().__init__(agent_num, config)

    @staticmethod
    def dense(inputs, width, name, activation=None):
        with tf.variable_scope(name):
            weights = tf.get_variable(
                'weights', [inputs.shape.as_list()[-1], width],
                initializer=tf.glorot_uniform_initializer(),
            )
            bias = tf.get_variable('bias', [width], initializer=tf.zeros_initializer())
            values = tf.matmul(inputs, weights) + bias
            return activation(values) if activation else values

    def qInput(self, graph_name):
        scope = f'{graph_name}_encoders'
        with tf.variable_scope(scope):
            embeddings = []
            for partner in self.config.modeled_neighbors:
                hidden = self.dense(self.stateInputFlat, 32, f'partner_{partner}_hidden', tf.nn.relu)
                embeddings.append(self.dense(hidden, 8, f'partner_{partner}_embedding', tf.nn.relu))
        self.encoder_variables[graph_name] = tf.trainable_variables(scope=scope)
        if graph_name == 'Q':
            self.online_embeddings = embeddings
        if self.reconstruct:
            embeddings = [tf.stop_gradient(z) for z in embeddings]
        return tf.concat([self.stateInputFlat, *embeddings], axis=1), self.inputSize + 8 * len(embeddings)

    def copyTargetQNetworkFunc(self):
        ops = super().copyTargetQNetworkFunc()
        ops.extend(
            target.assign(online)
            for online, target in zip(self.encoder_variables['Q'], self.encoder_variables['TQ'], strict=True)
        )
        return ops

    def trainingObjective(self):
        if not self.reconstruct:
            return self.cost
        with tf.variable_scope('partner_model'):
            normalized_predictions = []
            for partner, embedding in zip(self.config.modeled_neighbors, self.online_embeddings, strict=True):
                hidden = self.dense(embedding, 16, f'partner_{partner}_decoder', tf.nn.relu)
                normalized_predictions.append(self.dense(hidden, 3, f'partner_{partner}_output'))
            prediction = tf.stack(normalized_predictions, axis=1)
            shape = (len(self.config.modeled_neighbors), 3)
            mean = tf.get_variable('mean', shape, initializer=tf.zeros_initializer(), trainable=False)
            scale = tf.get_variable('scale', shape, initializer=tf.ones_initializer(), trainable=False)
            self.stats_input = tf.placeholder(tf.float32, (2, *shape))
            self.set_normalizer = [mean.assign(self.stats_input[0]), scale.assign(self.stats_input[1])]
            self.partner_input = tf.placeholder(tf.float32, (None, *shape))
            targets = (self.partner_input - mean) / scale
            self.partner_prediction = prediction * scale + mean
            self.reconstruction_loss = tf.reduce_mean(tf.reduce_sum(tf.square(prediction - targets), axis=(1, 2)))
            tf.summary.scalar('reconstruction_loss', self.reconstruction_loss)
        # Each loss has an independent gradient path through the shared optimizer.
        return self.cost + self.reconstruction_loss

    def makeTransition(self, action, reward, next_state, terminal):
        transition = super().makeTransition(action, reward, next_state, terminal)
        if self.reconstruct:
            transition.append(self.partner_targets)
        return transition

    def updateTrainingFeed(self, feed_dict, minibatch):
        if self.reconstruct:
            if not self.normalizer_fitted:
                # Replay contains only training episodes, up to the first update.
                warmup_targets = np.stack([transition[5] for transition in self.replayMemory])
                mean = warmup_targets.mean(axis=0)
                scale = warmup_targets.std(axis=0)
                scale[scale < 1e-6] = 1.0
                self.session.run(self.set_normalizer, {self.stats_input: [mean, scale]})
                self.normalizer_fitted = True
            feed_dict[self.partner_input] = np.stack([transition[5] for transition in minibatch])

    def predict_partners(self):
        return self.session.run(
            self.partner_prediction, {self.stateInput: [self.currentState]}
        )[0]
