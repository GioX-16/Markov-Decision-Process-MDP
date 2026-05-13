import numpy as np
from config import MOVE_PROB, SIDE_PROB


class Robot:
    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        self.position = self.env.start
        self.path = [self.env.start]
        self.total_reward = 0.0
        self.steps_taken = 0
        self.done = False

    def _stochastic_action(self, intended):
        r = np.random.random()
        if r < MOVE_PROB:
            return intended
        perp_map = {
            'up': ('left', 'right'),
            'down': ('right', 'left'),
            'left': ('down', 'up'),
            'right': ('up', 'down'),
        }
        left, right = perp_map[intended]
        if r < MOVE_PROB + SIDE_PROB:
            return left
        return right

    def step(self, intended_action):
        if self.done:
            return 0.0
        actual_action = self._stochastic_action(intended_action)
        new_pos = self.env._move(self.position, actual_action)
        if not self.env.is_valid(new_pos):
            new_pos = self.position
        prev_pos = self.position
        self.position = new_pos
        self.path.append(new_pos)
        self.steps_taken += 1
        reward = self.env.get_reward(prev_pos, new_pos)
        self.total_reward += reward
        if new_pos == self.env.goal:
            self.done = True
        return reward

    def act_with_policy(self, policy):
        if self.done:
            return 'done'
        action = policy[self.position]
        self.step(action)
        return action

    @property
    def episode_stats(self):
        return {
            'steps': self.steps_taken,
            'reward': self.total_reward,
            'reached_goal': self.done,
        }
