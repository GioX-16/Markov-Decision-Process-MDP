import math
import pygame
import numpy as np
from config import (
    GRID_SIZE, CELL_SIZE, GRID_OFFSET_X, GRID_OFFSET_Y,
    PANEL_START_X, PANEL_WIDTH, WINDOW_WIDTH, WINDOW_HEIGHT,
    BG_COLOR, PANEL_COLOR, PANEL_BORDER, EMPTY_CELL,
    OBSTACLE_COLOR, OBSTACLE_BORDER, GOAL_COLOR, GOAL_GLOW,
    ROBOT_COLOR, ROBOT_INNER, ROBOT_EYE, ROBOT_PUPIL,
    GRID_LINE, ARROW_COLOR, TEXT_COLOR, DIM_TEXT,
    TITLE_COLOR, SUCCESS_COLOR, WARNING_COLOR,
    FPS, ANIM_DURATION, GAP,
)


def _value_to_color(value, vmin, vmax):
    if vmax == vmin:
        t = 0.5
    else:
        t = (value - vmin) / (vmax - vmin)
    t = max(0.0, min(1.0, t))
    if t < 0.25:
        r, g, b = 0, t * 4, 1
    elif t < 0.5:
        t2 = (t - 0.25) * 4
        r, g, b = 0, 1, 1 - t2
    elif t < 0.75:
        t2 = (t - 0.5) * 4
        r, g, b = t2, 1, 0
    else:
        t2 = (t - 0.75) * 4
        r, g, b = 1, 1 - t2, 0
    return (int(r * 255), int(g * 255), int(b * 255))


class Visualizer:
    def __init__(self, env, solver, robot):
        self.env = env
        self.solver = solver
        self.robot = robot
        self.grid_pixels = env.size * CELL_SIZE

        pygame.init()
        pygame.font.init()
        self.screen = pygame.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT),
            pygame.HWSURFACE | pygame.DOUBLEBUF
        )
        pygame.display.set_caption("GridWorld MDP — Value Iteration")

        self.font_large = pygame.font.Font(None, 28)
        self.font_medium = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 17)

        self.clock = pygame.time.Clock()
        self.running = True
        self.mode = 'learning'
        self.playing = False
        self.show_values = True
        self.show_policy = True
        self.delay = 50
        self.vmin = 0.0
        self.vmax = 0.0
        self.goal_pulse = 0.0

        self.robot_animating = False
        self.robot_from = robot.position
        self.robot_to = robot.position
        self.robot_anim_t = 1.0
        self.robot_anim_duration = ANIM_DURATION

        self.panel_rect = pygame.Rect(
            PANEL_START_X, GRID_OFFSET_Y,
            PANEL_WIDTH, self.grid_pixels
        )

    def _cell_rect(self, pos):
        i, j = pos
        return pygame.Rect(
            GRID_OFFSET_X + j * CELL_SIZE,
            GRID_OFFSET_Y + i * CELL_SIZE,
            CELL_SIZE, CELL_SIZE
        )

    def _cell_center(self, pos):
        r = self._cell_rect(pos)
        return r.center

    def _interpolated_pos(self):
        if not self.robot_animating:
            return self.robot.position
        t = self.robot_anim_t
        fi, fj = self.robot_from
        ti, tj = self.robot_to
        return (fi + (ti - fi) * t, fj + (tj - fj) * t)

    def _draw_grid_background(self):
        gx, gy = GRID_OFFSET_X, GRID_OFFSET_Y
        pygame.draw.rect(
            self.screen, (18, 18, 26),
            (gx - 4, gy - 4, self.grid_pixels + 8, self.grid_pixels + 8),
            border_radius=4
        )

    def _draw_cells(self):
        for i in range(self.env.size):
            for j in range(self.env.size):
                pos = (i, j)
                rect = self._cell_rect(pos)

                if pos in self.env.obstacles:
                    pygame.draw.rect(self.screen, OBSTACLE_COLOR, rect)
                    pygame.draw.rect(self.screen, OBSTACLE_BORDER, rect, 2)
                    cx, cy = rect.center
                    off = CELL_SIZE // 4
                    pygame.draw.line(self.screen, (80, 80, 90),
                                     (cx - off, cy - off), (cx + off, cy + off), 3)
                    pygame.draw.line(self.screen, (80, 80, 90),
                                     (cx + off, cy - off), (cx - off, cy + off), 3)
                    continue

                if pos == self.env.goal:
                    glow = int(60 + 40 * math.sin(self.goal_pulse))
                    goal_glow = (glow, min(255, glow + 40), glow)
                    pygame.draw.rect(self.screen, goal_glow, rect.inflate(6, 6),
                                     border_radius=4)
                    pygame.draw.rect(self.screen, GOAL_COLOR, rect, border_radius=4)
                    pygame.draw.rect(self.screen, GOAL_GLOW, rect, 2, border_radius=4)
                    txt = self.font_medium.render("GOAL", True, (255, 255, 255))
                    tr = txt.get_rect(center=rect.center)
                    self.screen.blit(txt, tr)
                    continue

                color = EMPTY_CELL
                if self.show_values and self.solver.iteration > 0 and pos in self.solver.values:
                    color = _value_to_color(self.solver.values[pos], self.vmin, self.vmax)
                pygame.draw.rect(self.screen, color, rect)

        for i in range(self.env.size + 1):
            x = GRID_OFFSET_X + i * CELL_SIZE
            pygame.draw.line(
                self.screen, GRID_LINE,
                (x, GRID_OFFSET_Y), (x, GRID_OFFSET_Y + self.grid_pixels), 1
            )
            y = GRID_OFFSET_Y + i * CELL_SIZE
            pygame.draw.line(
                self.screen, GRID_LINE,
                (GRID_OFFSET_X, y), (GRID_OFFSET_X + self.grid_pixels, y), 1
            )

    def _draw_value_labels(self):
        if not self.show_values or self.solver.iteration == 0:
            return
        for pos in self.env.get_states():
            if self.env.is_terminal(pos):
                continue
            rect = self._cell_rect(pos)
            val = self.solver.values[pos]
            txt = self.font_small.render(f'{val:.2f}', True, (40, 40, 50))
            tr = txt.get_rect(center=(rect.centerx, rect.centery + CELL_SIZE // 4))
            self.screen.blit(txt, tr)

    def _draw_arrow(self, pos):
        if pos not in self.solver.policy:
            return
        action = self.solver.policy[pos]
        cx, cy = self._cell_center(pos)
        s = CELL_SIZE // 3

        arrows = {
            'up': [(cx, cy - s), (cx - 7, cy - s + 14), (cx + 7, cy - s + 14)],
            'down': [(cx, cy + s), (cx - 7, cy + s - 14), (cx + 7, cy + s - 14)],
            'left': [(cx - s, cy), (cx - s + 14, cy - 7), (cx - s + 14, cy + 7)],
            'right': [(cx + s, cy), (cx + s - 14, cy - 7), (cx + s - 14, cy + 7)],
        }
        pts = arrows.get(action)
        if pts:
            pygame.draw.polygon(self.screen, ARROW_COLOR, pts)
            pygame.draw.polygon(self.screen, (80, 80, 95), pts, 1)

    def _draw_policy_arrows(self):
        if not self.show_policy or self.solver.iteration == 0:
            return
        for pos in self.env.get_states():
            if self.env.is_terminal(pos):
                continue
            self._draw_arrow(pos)

    def _draw_path_trail(self):
        alpha_step = max(1, len(self.robot.path) // 20)
        for idx, p in enumerate(self.robot.path[:-1]):
            if idx % alpha_step != 0 and idx != len(self.robot.path) - 2:
                continue
            alpha = 80 + 175 * (idx / max(1, len(self.robot.path) - 1))
            a = int(min(255, alpha))
            rect = self._cell_rect(p)
            overlay = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            overlay.fill((76, 175, 80, a // 3))
            self.screen.blit(overlay, rect.topleft)
            pygame.draw.circle(
                self.screen, (*SUCCESS_COLOR, a // 2),
                self._cell_center(p), 4
            )

    def _draw_robot(self):
        if self.mode == 'learning' and not self.solver.converged:
            return
        pos = self._interpolated_pos()
        cx, cy = self._cell_center(pos)
        radius = CELL_SIZE // 3 - 2

        pygame.draw.circle(self.screen, (60, 60, 70), (cx + 2, cy + 2), radius)
        pygame.draw.circle(self.screen, ROBOT_COLOR, (cx, cy), radius)
        pygame.draw.circle(self.screen, (255, 150, 150), (cx, cy), radius, 2)

        eye_off = radius // 3
        eye_r = max(3, radius // 5)
        for ex in (cx - eye_off, cx + eye_off):
            pygame.draw.circle(self.screen, ROBOT_EYE, (ex, cy - 2), eye_r)
            pygame.draw.circle(self.screen, ROBOT_PUPIL, (ex, cy - 2), eye_r // 2)
        mouth_rect = pygame.Rect(cx - 4, cy + 3, 8, 3)
        pygame.draw.arc(self.screen, ROBOT_EYE, mouth_rect, 0, math.pi, 2)

    def _draw_start_marker(self):
        rect = self._cell_rect(self.env.start)
        pygame.draw.rect(self.screen, (33, 150, 243, 80), rect, 2, border_radius=2)
        txt = self.font_small.render("S", True, (100, 180, 255))
        tr = txt.get_rect(center=(rect.centerx, rect.centery + CELL_SIZE // 3))
        self.screen.blit(txt, tr)

    def _draw_panel(self):
        pygame.draw.rect(self.screen, PANEL_COLOR, self.panel_rect, border_radius=6)
        pygame.draw.rect(self.screen, PANEL_BORDER, self.panel_rect, 2, border_radius=6)
        px = self.panel_rect.x + 15
        py = self.panel_rect.y + 18

        title = self.font_large.render("MDP Control Panel", True, TITLE_COLOR)
        self.screen.blit(title, (px, py))
        py += 38
        pygame.draw.line(self.screen, PANEL_BORDER,
                         (px, py), (px + PANEL_WIDTH - 30, py), 2)
        py += 18

        status_items = [
            ("Mode", self.mode.title(), TEXT_COLOR),
            ("Iteration", str(self.solver.iteration), TEXT_COLOR),
            ("Status", self._status_text(), self._status_color()),
        ]
        for label, value, color in status_items:
            lbl = self.font_small.render(label + ":", True, DIM_TEXT)
            val = self.font_medium.render(value, True, color)
            self.screen.blit(lbl, (px, py))
            self.screen.blit(val, (px + 80, py))
            py += 26

        py += 10
        sep = self.font_small.render("—" * 14, True, DIM_TEXT)
        self.screen.blit(sep, (px, py))
        py += 20

        robot_header = self.font_medium.render("Robot", True, TITLE_COLOR)
        self.screen.blit(robot_header, (px, py))
        py += 28

        robot_info = [
            ("Pos", str(self.robot.position)),
            ("Steps", str(self.robot.steps_taken)),
            ("Reward", f"{self.robot.total_reward:.2f}"),
        ]
        for label, value in robot_info:
            lbl = self.font_small.render(label + ":", True, DIM_TEXT)
            val = self.font_small.render(value, True, TEXT_COLOR)
            self.screen.blit(lbl, (px + 5, py))
            self.screen.blit(val, (px + 70, py))
            py += 22

        py += 8
        self.screen.blit(sep, (px, py))
        py += 18

        algo_header = self.font_medium.render("Parameters", True, TITLE_COLOR)
        self.screen.blit(algo_header, (px, py))
        py += 28

        params = [
            ("Gamma", f"{0.95}"),
            ("Theta", f"{1e-6}"),
            ("Move Prob", f"{0.8}"),
            ("Side Prob", f"{0.1}"),
        ]
        for label, value in params:
            lbl = self.font_small.render(label + ":", True, DIM_TEXT)
            val = self.font_small.render(value, True, TEXT_COLOR)
            self.screen.blit(lbl, (px + 5, py))
            self.screen.blit(val, (px + 90, py))
            py += 22

        py = self.panel_rect.bottom - 175
        self.screen.blit(sep, (px, py))
        py += 18
        ctrl_header = self.font_medium.render("Controls", True, TITLE_COLOR)
        self.screen.blit(ctrl_header, (px, py))
        py += 26

        controls = [
            ("SPACE", "Play / Pause"),
            ("RIGHT", "Step forward"),
            ("R", "Reset"),
            ("+ / -", "Speed"),
            ("V", "Toggle values"),
            ("P", "Toggle policy"),
            ("TAB", "Switch mode"),
        ]
        for key, desc in controls:
            k = self.font_small.render(key, True, TITLE_COLOR)
            d = self.font_small.render(desc, True, DIM_TEXT)
            self.screen.blit(k, (px + 5, py))
            self.screen.blit(d, (px + 70, py))
            py += 20

    def _status_text(self):
        if self.mode == 'learning':
            if self.solver.converged:
                return "Converged!"
            return "Learning..."
        if self.robot.done:
            return "Goal Reached!"
        return "Navigating..."

    def _status_color(self):
        if self.mode == 'learning' and self.solver.converged:
            return SUCCESS_COLOR
        if self.mode == 'execution' and self.robot.done:
            return SUCCESS_COLOR
        if self.mode == 'execution' and not self.robot.done:
            return WARNING_COLOR
        return TEXT_COLOR

    def _update_value_range(self):
        vals = list(self.solver.values.values())
        if vals:
            self.vmin = min(vals)
            self.vmax = max(vals)

    def _step_learning(self):
        self.solver.step()
        self._update_value_range()

    def _step_execution(self):
        if self.robot.done:
            self.playing = False
            return
        prev = self.robot.position
        self.robot.act_with_policy(self.solver.policy)
        if prev != self.robot.position:
            self.robot_from = prev
            self.robot_to = self.robot.position
            self.robot_anim_t = 0.0
            self.robot_animating = True

    def _handle_key(self, key):
        if key == pygame.K_SPACE:
            self.playing = not self.playing
        elif key == pygame.K_RIGHT:
            if self.mode == 'learning':
                self._step_learning()
            elif self.mode == 'execution':
                self._step_execution()
        elif key == pygame.K_r:
            from value_iteration import ValueIteration
            self.solver.__init__(self.env)
            self.robot.reset()
            self.mode = 'learning'
            self.playing = False
            self.vmin = self.vmax = 0.0
        elif key == pygame.K_v:
            self.show_values = not self.show_values
        elif key == pygame.K_p:
            self.show_policy = not self.show_policy
        elif key == pygame.K_TAB:
            if self.solver.converged:
                self.mode = 'execution' if self.mode == 'learning' else 'learning'
                self.robot.reset()
                self.playing = False
        elif key in (pygame.K_PLUS, pygame.K_EQUALS):
            self.delay = max(10, self.delay - 10)
        elif key == pygame.K_MINUS:
            self.delay = min(500, self.delay + 10)

    def run(self):
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            self.goal_pulse += dt * 2

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self._handle_key(event.key)

            if self.robot_animating:
                self.robot_anim_t += dt / self.robot_anim_duration
                if self.robot_anim_t >= 1.0:
                    self.robot_anim_t = 1.0
                    self.robot_animating = False
                    self.robot.position = self.robot_to

            if self.playing and not self.robot_animating:
                if self.mode == 'learning' and not self.solver.converged:
                    self._step_learning()
                elif self.mode == 'execution':
                    self._step_execution()
                pygame.time.wait(self.delay)

            self.screen.fill(BG_COLOR)
            self._draw_grid_background()
            self._draw_cells()
            self._draw_value_labels()
            self._draw_policy_arrows()
            self._draw_start_marker()
            self._draw_path_trail()
            self._draw_robot()
            self._draw_panel()
            pygame.display.flip()

        pygame.quit()
