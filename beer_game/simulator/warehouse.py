"""Warehouse-specific observations and optional partner diagnostics."""
import numpy as np

from beer_game.models.agent_model import AgentModelDQN
from .game import clBeerGame
from .layout import NEIGHBORS, POLICY, PARTNERS, WAREHOUSE


class WarehouseGame(clBeerGame):
    reconstruction_errors = None
    trajectory = None

    def createAgent(self):
        if self.config.warehouse_model in ('am', 'matched'):
            return super().createAgent(brain_factory=AgentModelDQN)
        return super().createAgent()

    def handelAction(self):
        super().handelAction()
        if self.trajectory is not None:
            player = self.players[WAREHOUSE]
            self.trajectory['history'].append(player.brain.currentState[:, :5].copy())
            self.trajectory['q_values'].append(player.brain.last_q_values.copy())
            self.trajectory['action_index'].append(np.argmax(player.action))
        if self.config.warehouse_model == 'am':
            brain = self.players[WAREHOUSE].brain
            if self.playType == 'train' or self.reconstruction_errors is not None or self.trajectory is not None:
                # hist2 records pre-order IL and OO and the executed order q.
                targets = np.array([
                    [self.players[index].hist2[-1][column] for column in (1, 2, 5)]
                    for index in self.config.modeled_neighbors
                ], dtype=np.float32)
                if self.playType == 'train':
                    brain.partner_targets = targets
                elif self.trajectory is not None:
                    prediction, *embeddings = brain.session.run(
                        [brain.partner_prediction, *brain.online_embeddings],
                        {brain.stateInput: [brain.currentState]},
                    )
                    self.trajectory['prediction'].append(prediction[0])
                    self.trajectory['embedding'].append([embedding[0] for embedding in embeddings])
                    if self.reconstruction_errors is not None:
                        self.reconstruction_errors.append(prediction[0] - targets)
                else:
                    self.reconstruction_errors.append(brain.predict_partners() - targets)

    def set_partners(self, combination):
        for index, policy in zip(PARTNERS, combination, strict=True):
            player = self.players[index]
            player.compTypeTrain = player.compTypeTest = POLICY[policy]

    def neighbor_state(self):
        return np.array([
            value
            for index in NEIGHBORS
            for value in (self.players[index].IL, self.players[index].OO)
        ])

    def resetGame(self, demand, playType):
        super().resetGame(demand, playType)
        if self.config.warehouse_model == 'oracle':
            warehouse = self.players[WAREHOUSE]
            observation = np.concatenate((warehouse.getCurState(0), self.neighbor_state()))
            warehouse.brain.setInitState(observation)

    def next(self):
        super().next()
        if self.trajectory is not None:
            self.trajectory['shipment'].append(self.period_shipments.copy())
        if self.config.warehouse_model == 'oracle':
            warehouse = self.players[WAREHOUSE]
            warehouse.nextObservation = np.concatenate((
                warehouse.nextObservation, self.neighbor_state()
            ))
