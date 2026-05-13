import numpy as np
from config import GAMMA, THETA


class ValueIteration:
    def __init__(self, env):
        self.env = env
        self.gamma = GAMMA
        self.theta = THETA
        self.values = {}
        self.policy = {}
        self._iteration = 0
        self._converged = False
        self.delta_history = []

        for state in env.get_states():
            self.values[state] = 0.0
            self.policy[state] = 'up'

    @property
    def iteration(self):
        return self._iteration

    @property
    def converged(self):
        return self._converged

    def _get_action_value(self, state, action):
        total = 0.0
        for next_state, prob in self.env.get_transition_probs(state, action):
            reward = self.env.get_reward(state, next_state)
            total += prob * (reward + self.gamma * self.values[next_state])
        return total

    def step(self):
        if self._converged:
            return 0.0

        new_values = self.values.copy()
        delta = 0.0

        for state in self.env.get_states():
            if self.env.is_terminal(state):
                continue
            action_values = [
                self._get_action_value(state, a) for a in self.env.actions
            ]
            best_value = max(action_values)
            delta = max(delta, abs(best_value - self.values[state]))
            new_values[state] = best_value

        self.values = new_values
        self._iteration += 1
        self.delta_history.append(delta)

        for state in self.env.get_states():
            if self.env.is_terminal(state):
                continue
            action_values = [
                self._get_action_value(state, a) for a in self.env.actions
            ]
            best_idx = int(np.argmax(action_values))
            self.policy[state] = self.env.actions[best_idx]

        if delta < self.theta:
            self._converged = True

        return delta

    def solve(self, max_iterations=500):
        while not self._converged and self._iteration < max_iterations:
            self.step()
        return self.values, self.policy
