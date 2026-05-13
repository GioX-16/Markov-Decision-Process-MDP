import math

GRID_SIZE = 8
CELL_SIZE = 72
GRID_OFFSET_X = 36
GRID_OFFSET_Y = 36
PANEL_WIDTH = 280
GAP = 24
GRID_PIXELS = GRID_SIZE * CELL_SIZE
WINDOW_WIDTH = GRID_OFFSET_X + GRID_PIXELS + GAP + PANEL_WIDTH + 24
WINDOW_HEIGHT = GRID_OFFSET_Y + GRID_PIXELS + GRID_OFFSET_Y
PANEL_START_X = GRID_OFFSET_X + GRID_PIXELS + GAP

BG_COLOR = (10, 10, 20)
PANEL_COLOR = (16, 16, 30)
PANEL_BORDER = (40, 40, 65)
FLOOR_COLOR = (18, 20, 32)
FLOOR_GRID = (28, 30, 48)
FLOOR_GRID_BRIGHT = (38, 42, 65)
OBSTACLE_TOP = (55, 58, 75)
OBSTACLE_LEFT = (40, 42, 58)
OBSTACLE_RIGHT = (30, 32, 45)
OBSTACLE_INNER = (65, 68, 88)
GOAL_COLOR = (0, 255, 136)
GOAL_GLOW = (0, 200, 100)
GOAL_RING = (0, 255, 136, 60)
START_GLOW = (0, 150, 255)
START_COLOR = (0, 120, 255)

ROBOT_BODY = (0, 200, 255)
ROBOT_BODY_DARK = (0, 150, 200)
ROBOT_ACCENT = (0, 255, 255)
ROBOT_SENSOR = (255, 100, 100)
ROBOT_WHEEL = (30, 35, 50)
ROBOT_GLOW = (0, 180, 255, 40)
TEXT_COLOR = (210, 215, 230)
DIM_TEXT = (120, 125, 150)
TITLE_COLOR = (0, 200, 255)
SUCCESS_COLOR = (0, 255, 136)
WARNING_COLOR = (255, 200, 50)
CHART_LINE = (0, 200, 255)
CHART_FILL = (0, 200, 255, 30)
CHART_GRID = (30, 32, 50)

OBSTACLES = {
    (1, 1), (2, 1), (3, 1),
    (1, 3), (2, 3),
    (5, 5), (5, 6), (6, 5),
}

GAMMA = 0.95
THETA = 1e-6
MOVE_PROB = 0.8
SIDE_PROB = 0.1
STEP_PENALTY = -0.1
GOAL_REWARD = 10.0
OBSTACLE_PENALTY = -5.0

FPS = 60
ANIM_DURATION = 0.28
MAX_PARTICLES = 200
CHART_HEIGHT = 80
CHART_WIDTH = PANEL_WIDTH - 30


def lerp_color(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def hsv_to_rgb(h, s, v):
    h = h % 1.0
    hi = int(h * 6)
    f = h * 6 - hi
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    r, g, b = {
        0: (v, t, p), 1: (q, v, p), 2: (p, v, t),
        3: (p, q, v), 4: (t, p, v), 5: (v, p, q),
    }[hi]
    return (int(r * 255), int(g * 255), int(b * 255))


def value_to_color(value, vmin, vmax):
    if vmax == vmin:
        t = 0.0
    else:
        t = (value - vmin) / (vmax - vmin)
    t = max(0.0, min(1.0, t))
    hue = 0.6 - t * 0.6
    return hsv_to_rgb(hue, 0.7, 0.7 + t * 0.3)
