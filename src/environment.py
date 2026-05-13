from config import (
    GRID_SIZE, OBSTACLES, MOVE_PROB, SIDE_PROB, GAMMA,
    STEP_PENALTY, GOAL_REWARD, OBSTACLE_PENALTY
)


class GridWorld:
    def __init__(self, size=GRID_SIZE):
        self.size = size
        self.start = (0, 0)
        self.goal = (size - 1, size - 1)
        self.obstacles = OBSTACLES
        self.actions = ['up', 'down', 'left', 'right']

    def is_valid(self, pos):
        i, j = pos
        if i < 0 or i >= self.size or j < 0 or j >= self.size:
            return False
        if pos in self.obstacles:
            return False
        return True

    def get_states(self):
        return [
            (i, j)
            for i in range(self.size)
            for j in range(self.size)
            if (i, j) not in self.obstacles
        ]

    def is_terminal(self, state):
        return state == self.goal

    def get_reward(self, state, next_state):
        if next_state == self.goal:
            return GOAL_REWARD
        if next_state in self.obstacles:
            return OBSTACLE_PENALTY
        return STEP_PENALTY

    def _move(self, pos, action):
        i, j = pos
        moves = {'up': (i - 1, j), 'down': (i + 1, j),
                 'left': (i, j - 1), 'right': (i, j + 1)}
        return moves[action]

    def _perpendicular(self, action, side):
        perp = {
            'up': {'left': 'left', 'right': 'right'},
            'down': {'left': 'right', 'right': 'left'},
            'left': {'left': 'down', 'right': 'up'},
            'right': {'left': 'up', 'right': 'down'},
        }
        return perp[action][side]

    def get_transition_probs(self, state, action):
        if self.is_terminal(state):
            return [(state, 1.0)]

        outcomes = {}
        intended = self._move(state, action)
        outcomes[intended if self.is_valid(intended) else state] = MOVE_PROB

        left_action = self._perpendicular(action, 'left')
        left = self._move(state, left_action)
        outcomes[left if self.is_valid(left) else state] = SIDE_PROB

        right_action = self._perpendicular(action, 'right')
        right = self._move(state, right_action)
        outcomes[right if self.is_valid(right) else state] = SIDE_PROB

        return list(outcomes.items())
