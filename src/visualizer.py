import math
import random
import pygame
import numpy as np
from config import (
    GRID_SIZE, CELL_SIZE, GRID_OFFSET_X, GRID_OFFSET_Y,
    PANEL_START_X, PANEL_WIDTH, WINDOW_WIDTH, WINDOW_HEIGHT,
    BG_COLOR, PANEL_COLOR, PANEL_BORDER, FLOOR_COLOR, FLOOR_GRID,
    OBSTACLE_TOP, OBSTACLE_LEFT, OBSTACLE_RIGHT, OBSTACLE_INNER,
    GOAL_COLOR, GOAL_GLOW, GOAL_RING, START_GLOW, START_COLOR,
    ROBOT_BODY, ROBOT_BODY_DARK, ROBOT_ACCENT, ROBOT_SENSOR,
    ROBOT_WHEEL, ROBOT_GLOW, TEXT_COLOR, DIM_TEXT, TITLE_COLOR,
    SUCCESS_COLOR, WARNING_COLOR, CHART_LINE, CHART_FILL, CHART_GRID,
    FPS, ANIM_DURATION, MAX_PARTICLES, CHART_HEIGHT, CHART_WIDTH,
    value_to_color, lerp_color,
)

ACTION_VECTORS = {
    'up': (0, -1), 'down': (0, 1),
    'left': (-1, 0), 'right': (1, 0),
}
ACTION_ANGLES = {
    'up': 270, 'down': 90, 'left': 180, 'right': 0,
}


class Particle:
    def __init__(self, x, y, vx, vy, color, lifetime, size=2, gravity=0):
        self.x, self.y = x, y
        self.vx, self.vy = vx, vy
        self.color = color
        self.lifetime = lifetime
        self.max_life = lifetime
        self.size = size
        self.gravity = gravity

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += self.gravity * dt
        self.lifetime -= dt
        return self.lifetime > 0

    def draw(self, screen, offset_x, offset_y):
        alpha = max(0, int(255 * (self.lifetime / self.max_life)))
        r, g, b = self.color
        c = (min(255, r), min(255, g), min(255, b))
        s = max(1, int(self.size * (self.lifetime / self.max_life)))
        px = int(self.x) + offset_x
        py = int(self.y) + offset_y
        surf = pygame.Surface((s * 2, s * 2), pygame.SRCALPHA)
        pygame.draw.circle(surf, (*c, alpha), (s, s), s)
        screen.blit(surf, (px - s, py - s))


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
        pygame.display.set_caption("GridWorld MDP — Robot Simulation")

        self.font_large = pygame.font.Font(None, 30)
        self.font_medium = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 17)
        self.font_tiny = pygame.font.Font(None, 14)

        self.clock = pygame.time.Clock()
        self.running = True
        self.mode = 'learning'
        self.playing = False
        self.show_policy = True
        self.show_values = True
        self.showing_report = False
        self.report_scroll = 0
        self.delay = 40
        self.vmin = 0.0
        self.vmax = 0.0
        self.time = 0.0
        self.goal_pulse = 0.0
        self.total_time = 0.0
        self.particles = []
        self.celebration_active = False
        self.celebration_timer = 0.0
        self.converged_flash = 0.0

        self.walk_frame = 0.0
        self.robot_facing = 0
        self.target_facing = 0
        self.robot_bob = 0.0
        self.robot_animating = False
        self.robot_from = robot.position
        self.robot_to = robot.position
        self.robot_anim_t = 1.0
        self.robot_anim_duration = ANIM_DURATION

        self.panel_rect = pygame.Rect(
            PANEL_START_X, GRID_OFFSET_Y,
            PANEL_WIDTH, self.grid_pixels
        )

        self._surface_cache = {}

    def _cached_font(self, font, text, color, aa=True):
        key = (id(font), text, color)
        if key not in self._surface_cache:
            self._surface_cache[key] = font.render(text, aa, color)
        return self._surface_cache[key]

    def _clear_cache(self):
        self._surface_cache.clear()

    # ── Geometry ──────────────────────────────────────────────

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

    def _to_screen(self, grid_i, grid_j):
        return (GRID_OFFSET_X + grid_j * CELL_SIZE, GRID_OFFSET_Y + grid_i * CELL_SIZE)

    def _interpolated_pos(self):
        if not self.robot_animating:
            return self.robot.position
        t = self.robot_anim_t
        fi, fj = self.robot_from
        ti, tj = self.robot_to
        return (fi + (ti - fi) * t, fj + (tj - fj) * t)

    # ── Particles ─────────────────────────────────────────────

    def _spawn_trail(self, pos):
        cx, cy = self._cell_center(pos)
        for _ in range(3):
            self.particles.append(Particle(
                cx + random.uniform(-6, 6),
                cy + random.uniform(-6, 6),
                random.uniform(-15, 15),
                random.uniform(-20, -5),
                (80, 160, 255),
                random.uniform(0.3, 0.7),
                random.uniform(1.5, 3.0),
            ))

    def _spawn_goal_burst(self, pos):
        cx, cy = self._cell_center(pos)
        for _ in range(40):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(40, 120)
            colors = [(0, 255, 136), (0, 200, 255), (255, 255, 100)]
            self.particles.append(Particle(
                cx, cy,
                math.cos(angle) * speed,
                math.sin(angle) * speed,
                random.choice(colors),
                random.uniform(0.8, 2.0),
                random.uniform(2, 5),
                gravity=30,
            ))

    def _spawn_ambient_particles(self):
        if len(self.particles) > MAX_PARTICLES - 10:
            return
        for pos in self.env.get_states():
            if pos == self.env.goal and random.random() < 0.15:
                cx, cy = self._cell_center(pos)
                self.particles.append(Particle(
                    cx + random.uniform(-10, 10),
                    cy + random.uniform(-8, 8),
                    random.uniform(-3, 3),
                    random.uniform(-12, -4),
                    (0, 255, 136),
                    random.uniform(0.5, 1.2),
                    random.uniform(1, 2.5),
                ))

    def _update_particles(self, dt):
        self.particles = [p for p in self.particles if p.update(dt)]

    def _draw_particles(self):
        for p in self.particles:
            p.draw(self.screen, 0, 0)

    # ── Drawing ───────────────────────────────────────────────

    def _draw_floor(self):
        for i in range(self.env.size):
            for j in range(self.env.size):
                x, y = self._to_screen(i, j)
                rect = pygame.Rect(x, y, CELL_SIZE, CELL_SIZE)
                shade = 1.0 + 0.03 * ((i + j) % 2 - 0.5)
                c = tuple(int(v * shade) for v in FLOOR_COLOR)
                pygame.draw.rect(self.screen, c, rect)
                if i < self.env.size - 1:
                    ox, oy = self._to_screen(i + 1, j)
                    pygame.draw.line(self.screen, FLOOR_GRID,
                                     (x, oy), (x + CELL_SIZE, oy), 1)
                if j < self.env.size - 1:
                    ox, oy = self._to_screen(i, j + 1)
                    pygame.draw.line(self.screen, FLOOR_GRID,
                                     (ox, y), (ox, y + CELL_SIZE), 1)

        border = pygame.Rect(
            GRID_OFFSET_X - 2, GRID_OFFSET_Y - 2,
            self.grid_pixels + 4, self.grid_pixels + 4
        )
        pygame.draw.rect(self.screen, PANEL_BORDER, border, 2)

    def _draw_obstacle(self, pos):
        rect = self._cell_rect(pos)
        x, y, w, h = rect
        inset = 3

        top = (x + inset, y + inset, w - 2 * inset, h - 2 * inset)
        pygame.draw.rect(self.screen, OBSTACLE_TOP,
                         pygame.Rect(*top), border_radius=3)
        pygame.draw.rect(self.screen, OBSTACLE_LEFT,
                         (x + inset, y + h - inset - 4, w - 2 * inset, 4),
                         border_bottom_left_radius=3)
        pygame.draw.rect(self.screen, OBSTACLE_RIGHT,
                         (x + w - inset - 4, y + inset, 4, h - 2 * inset),
                         border_top_right_radius=3)
        inner = (x + inset + 4, y + inset + 4, w - 2 * inset - 8, h - 2 * inset - 8)
        pygame.draw.rect(self.screen, OBSTACLE_INNER,
                         pygame.Rect(*inner), border_radius=2)

        cx, cy = rect.center
        off = CELL_SIZE // 4
        for dx, dy in [(-1, -1), (1, 1)]:
            pygame.draw.line(self.screen, (80, 85, 110),
                             (cx + dx * off - 4, cy + dy * off - 4),
                             (cx + dx * off + 4, cy + dy * off + 4), 2)

    def _draw_goal(self):
        pos = self.env.goal
        cx, cy = self._cell_center(pos)
        pulse = math.sin(self.goal_pulse) * 0.3 + 0.7

        for r in range(8, 0, -1):
            radius = int(CELL_SIZE * 0.6 * pulse * (r / 10))
            alpha = int(30 * (1 - r / 10))
            surf = pygame.Surface((radius * 2, radius * 2), pygame.SRCALPHA)
            pygame.draw.circle(surf, (*GOAL_COLOR, alpha),
                               (radius, radius), radius)
            self.screen.blit(surf, (cx - radius, cy - radius))

        glow_r = int(CELL_SIZE * 0.45 * pulse)
        surf = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
        pygame.draw.circle(surf, (*GOAL_GLOW, 60),
                           (glow_r, glow_r), glow_r)
        self.screen.blit(surf, (cx - glow_r, cy - glow_r))

        inner_r = int(CELL_SIZE * 0.35)
        pygame.draw.circle(self.screen, GOAL_COLOR, (cx, cy), inner_r)
        pygame.draw.circle(self.screen, (255, 255, 255),
                           (cx, cy), inner_r, 2)

        txt = self.font_small.render("G", True, (10, 10, 20))
        tr = txt.get_rect(center=(cx, cy))
        self.screen.blit(txt, tr)

    def _draw_start(self):
        pos = self.env.start
        cx, cy = self._cell_center(pos)
        pulse = math.sin(self.goal_pulse * 1.5) * 0.15 + 0.85
        r = int(CELL_SIZE * 0.3 * pulse)

        surf = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(surf, (*START_GLOW, 40),
                           (r, r), r)
        self.screen.blit(surf, (cx - r, cy - r))
        pygame.draw.circle(self.screen, START_COLOR, (cx, cy),
                           int(CELL_SIZE * 0.2), 2)
        txt = self.font_small.render("S", True, START_COLOR)
        tr = txt.get_rect(center=(cx, cy))
        self.screen.blit(txt, tr)

    def _draw_value_heatmap(self):
        if self.solver.iteration == 0:
            return
        for pos in self.env.get_states():
            if pos in self.env.obstacles or self.env.is_terminal(pos):
                continue
            rect = self._cell_rect(pos)
            val = self.solver.values[pos]
            color = value_to_color(val, self.vmin, self.vmax)
            surf = pygame.Surface((CELL_SIZE, CELL_SIZE), pygame.SRCALPHA)
            surf.fill((*color, 140))
            self.screen.blit(surf, rect.topleft)

    def _draw_value_label(self, pos):
        if self.solver.iteration == 0:
            return
        rect = self._cell_rect(pos)
        val = self.solver.values[pos]
        txt = self.font_tiny.render(f'{val:.2f}', True, (180, 190, 210))
        tr = txt.get_rect(center=(rect.centerx, rect.bottom - 10))
        self.screen.blit(txt, tr)

    def _draw_policy_arrow(self, pos):
        if pos not in self.solver.policy:
            return
        action = self.solver.policy[pos]
        cx, cy = self._cell_center(pos)
        s = CELL_SIZE // 3

        base_arrows = {
            'up': [(0, -s), (-6, -s + 12), (6, -s + 12)],
            'down': [(0, s), (-6, s - 12), (6, s - 12)],
            'left': [(-s, 0), (-s + 12, -6), (-s + 12, 6)],
            'right': [(s, 0), (s - 12, -6), (s - 12, 6)],
        }
        pts = [(cx + dx, cy + dy) for dx, dy in base_arrows[action]]
        pygame.draw.polygon(self.screen, TITLE_COLOR, pts)
        pygame.draw.polygon(self.screen, (200, 230, 255), pts, 1)

    # ── Robot ─────────────────────────────────────────────────

    def _draw_robot(self):
        if self.mode == 'learning' and not self.solver.converged:
            return
        pos = self._interpolated_pos()
        cx, cy = self._cell_center(pos)

        body_r = CELL_SIZE // 3 - 2
        wheel_w = body_r * 0.6
        wheel_h = 6
        wobble = math.sin(self.walk_frame * math.pi * 2) * 2 if self.robot_animating else 0
        bob = abs(math.sin(self.walk_frame * math.pi * 2)) * 2 if self.robot_animating else 0
        cy += bob

        angle_rad = math.radians(self.robot_facing)

        # Glow
        for gr in range(6, 0, -1):
            rad = body_r + gr * 3
            surf = pygame.Surface((rad * 2, rad * 2), pygame.SRCALPHA)
            alpha = max(0, 30 - gr * 4)
            pygame.draw.circle(surf, (*ROBOT_GLOW[:3], alpha),
                               (rad, rad), rad)
            self.screen.blit(surf, (cx - rad, cy - rad))

        # Shadow
        pygame.draw.ellipse(self.screen, (0, 0, 0, 60),
                            (cx - body_r + 3, cy + body_r - 2,
                             body_r * 2, body_r * 0.4))

        # Wheels
        perp_angle = angle_rad + math.pi / 2
        wheel_speed = 3 if self.robot_animating else 0
        for side in (-1, 1):
            wx = cx + math.cos(perp_angle) * body_r * 0.85 * side
            wy = cy + math.sin(perp_angle) * body_r * 0.85 * side
            wheel_rect = pygame.Rect(
                int(wx - wheel_w / 2), int(wy - wheel_h / 2),
                int(wheel_w), wheel_h
            )
            rotated = pygame.Surface((int(wheel_w), wheel_h), pygame.SRCALPHA)
            rotated.fill(ROBOT_WHEEL)
            ticks = int(self.walk_frame * wheel_speed) % 8
            for t in range(ticks):
                yy = wheel_h // 2 + int(math.sin(t * math.pi / 4) * wheel_h * 0.3)
                pygame.draw.line(rotated, (50, 55, 75),
                                 (2, yy), (wheel_w - 2, yy), 1)
            rot = pygame.transform.rotate(rotated, -self.robot_facing)
            r = rot.get_rect(center=(wx, wy))
            self.screen.blit(rot, r)

        # Body
        body_surf = pygame.Surface((body_r * 2, body_r * 2), pygame.SRCALPHA)
        pygame.draw.circle(body_surf, ROBOT_BODY_DARK, (body_r, body_r), body_r)
        pygame.draw.circle(body_surf, ROBOT_BODY, (body_r, body_r), body_r - 2)
        rot_body = pygame.transform.rotate(body_surf, -self.robot_facing)
        br = rot_body.get_rect(center=(cx, cy))
        self.screen.blit(rot_body, br)

        # Direction triangle
        d_angle = angle_rad
        tip = (cx + math.cos(d_angle) * body_r * 0.7,
               cy + math.sin(d_angle) * body_r * 0.7)
        bl = (cx + math.cos(d_angle + 2.3) * body_r * 0.5,
              cy + math.sin(d_angle + 2.3) * body_r * 0.5)
        br = (cx + math.cos(d_angle - 2.3) * body_r * 0.5,
              cy + math.sin(d_angle - 2.3) * body_r * 0.5)
        pygame.draw.polygon(self.screen, ROBOT_ACCENT, [tip, bl, br])

        # Sensors
        for side in (-1, 1):
            sa = angle_rad + side * 0.6
            sx = cx + math.cos(sa) * body_r * 0.5
            sy = cy + math.sin(sa) * body_r * 0.5
            sr = 3
            glow = pygame.Surface((sr * 4, sr * 4), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*ROBOT_SENSOR, 80),
                               (sr * 2, sr * 2), sr * 2)
            self.screen.blit(glow, (int(sx) - sr * 2, int(sy) - sr * 2))
            pygame.draw.circle(self.screen, ROBOT_SENSOR, (int(sx), int(sy)), sr)
            pygame.draw.circle(self.screen, (255, 200, 200),
                               (int(sx), int(sy)), sr - 1)

        # Center dot
        pygame.draw.circle(self.screen, ROBOT_ACCENT,
                           (int(cx), int(cy)), 2)

    # ── Path trail ────────────────────────────────────────────

    def _draw_path(self):
        path = self.robot.path
        if len(path) < 2:
            return
        points = [self._cell_center(p) for p in path]
        actions = self.robot.action_history

        for i in range(len(points) - 1):
            t = i / max(1, len(points) - 2)
            alpha = int(80 + 175 * t)
            width = max(1, int(3 * t))
            pygame.draw.line(self.screen, (*SUCCESS_COLOR, alpha),
                             points[i], points[i + 1], width)

            mid = ((points[i][0] + points[i + 1][0]) // 2,
                   (points[i][1] + points[i + 1][1]) // 2)

            if i < len(actions):
                a = actions[i]
                action_text = a['intended'][:3].upper()

                action_label = self.font_tiny.render(
                    f"{a['step']}:{action_text}", True, (200, 230, 255))
                label_r = action_label.get_rect(center=(mid[0], mid[1] - 8))
                bg = pygame.Rect(label_r.x - 2, label_r.y - 1,
                                 label_r.w + 4, label_r.h + 2)
                pygame.draw.rect(self.screen, (10, 10, 20, 180), bg,
                                 border_radius=3)
                pygame.draw.rect(self.screen, (40, 45, 70), bg, 1,
                                 border_radius=3)
                self.screen.blit(action_label, label_r)

            step_dot_r = max(3, int(6 * t + 2))
            dot_color = (100, 200, 255) if i % 2 == 0 else (80, 180, 220)
            pygame.draw.circle(self.screen, dot_color, points[i], step_dot_r)

    # ── Convergence chart ─────────────────────────────────────

    def _draw_chart(self, x, y, w, h):
        pygame.draw.rect(self.screen, (12, 12, 24),
                         (x, y, w, h), border_radius=4)
        pygame.draw.rect(self.screen, CHART_GRID,
                         (x, y, w, h), 1, border_radius=4)
        data = self.solver.delta_history
        if len(data) < 2:
            txt = self.font_tiny.render("Convergence — waiting for data...",
                                        True, DIM_TEXT)
            self.screen.blit(txt, (x + 6, y + h // 2 - 6))
            return

        max_d = max(data)
        if max_d == 0:
            return
        pts = []
        for i, d in enumerate(data):
            px = x + w * i / max(1, len(data) - 1)
            py = y + h - (d / max_d) * (h - 8) - 4
            pts.append((px, py))

        if len(pts) > 1:
            fill = [(x, y + h)] + [(int(p[0]), int(p[1])) for p in pts] + [(x + w, y + h)]
            if len(fill) > 2:
                surf = pygame.Surface((w, h), pygame.SRCALPHA)
                pygame.draw.polygon(surf, (*CHART_LINE[:3], 30), fill)
                self.screen.blit(surf, (x, y))
            for i in range(len(pts) - 1):
                alpha = 100 + int(155 * i / len(pts))
                c = (min(255, CHART_LINE[0]), min(255, CHART_LINE[1]),
                     min(255, CHART_LINE[2]), alpha)
                pygame.draw.line(self.screen, c, pts[i], pts[i + 1], 2)

            last = pts[-1]
            pygame.draw.circle(self.screen, CHART_LINE,
                               (int(last[0]), int(last[1])), 3)
            pygame.draw.circle(self.screen, (255, 255, 255),
                               (int(last[0]), int(last[1])), 1)

        label = f'Δ={data[-1]:.2e}  iter={len(data)}'
        txt = self.font_tiny.render(label, True, DIM_TEXT)
        self.screen.blit(txt, (x + 4, y + 2))

    # ── Panel ─────────────────────────────────────────────────

    def _draw_panel(self):
        pr = self.panel_rect
        pygame.draw.rect(self.screen, PANEL_COLOR, pr, border_radius=8)
        pygame.draw.rect(self.screen, PANEL_BORDER, pr, 2, border_radius=8)
        px = pr.x + 14

        # ── Title ──
        y = pr.y + 16
        title = self._cached_font(self.font_large, "MDP  GridWorld",
                                  TITLE_COLOR)
        self.screen.blit(title, (px, y))
        y += 32
        sub = self._cached_font(self.font_tiny,
                                "Markov Decision Process · Robot Simulation",
                                DIM_TEXT)
        self.screen.blit(sub, (px, y))
        y += 24

        # ── Divider ──
        pygame.draw.line(self.screen, PANEL_BORDER,
                         (px, y), (px + PANEL_WIDTH - 28, y), 1)
        y += 14

        # ── Mode / Status ──
        mode_color = SUCCESS_COLOR if self.mode == 'execution' else TITLE_COLOR
        lbl1 = self._cached_font(self.font_small, "MODE", DIM_TEXT)
        val1 = self._cached_font(self.font_medium, self.mode.upper(), mode_color)
        self.screen.blit(lbl1, (px, y))
        self.screen.blit(val1, (px + 50, y))
        y += 24

        lbl2 = self._cached_font(self.font_small, "STATUS", DIM_TEXT)
        status = self._status_text()
        sc = self._status_color()
        val2 = self._cached_font(self.font_medium, status, sc)
        self.screen.blit(lbl2, (px, y))
        self.screen.blit(val2, (px + 50, y))
        y += 24

        lbl3 = self._cached_font(self.font_small, "ITER", DIM_TEXT)
        val3 = self._cached_font(self.font_medium, str(self.solver.iteration),
                                 TEXT_COLOR)
        self.screen.blit(lbl3, (px, y))
        self.screen.blit(val3, (px + 50, y))
        y += 28

        # ── Convergence chart ──
        cx, cy = px, y
        self._draw_chart(cx, cy, CHART_WIDTH, CHART_HEIGHT)
        y += CHART_HEIGHT + 14

        # ── Divider ──
        pygame.draw.line(self.screen, PANEL_BORDER,
                         (px, y), (px + PANEL_WIDTH - 28, y), 1)
        y += 12

        # ── Robot stats ──
        rh = self._cached_font(self.font_small, "ROBOT", TITLE_COLOR)
        self.screen.blit(rh, (px, y))
        y += 22
        for label, key in [("Position", "pos"), ("Steps", "steps"),
                           ("Reward", "reward")]:
            lbl = self._cached_font(self.font_tiny, label, DIM_TEXT)
            vals = {"pos": str(self.robot.position),
                    "steps": str(self.robot.steps_taken),
                    "reward": f"{self.robot.total_reward:.2f}"}
            val = self._cached_font(self.font_tiny, vals[key], TEXT_COLOR)
            self.screen.blit(lbl, (px + 4, y))
            self.screen.blit(val, (px + 68, y))
            y += 18
        y += 6

        if self.robot.done:
            done_txt = self._cached_font(self.font_small,
                                         "★ GOAL REACHED ★", SUCCESS_COLOR)
            tr = done_txt.get_rect(center=(pr.centerx, y + 10))
            self.screen.blit(done_txt, tr)
            y += 30

        # ── Divider ──
        pygame.draw.line(self.screen, PANEL_BORDER,
                         (px, y), (px + PANEL_WIDTH - 28, y), 1)
        y += 10

        # ── Parameters ──
        ph = self._cached_font(self.font_small, "PARAMETERS", TITLE_COLOR)
        self.screen.blit(ph, (px, y))
        y += 22
        params = [
            ("γ (discount)", f"{0.95}"),
            ("θ (threshold)", f"{1e-6:.0e}"),
            ("Move prob.", f"{0.8}"),
            ("Side prob.", f"{0.1}"),
        ]
        for label, value in params:
            lbl = self._cached_font(self.font_tiny, label, DIM_TEXT)
            val = self._cached_font(self.font_tiny, value, TEXT_COLOR)
            self.screen.blit(lbl, (px + 4, y))
            self.screen.blit(val, (px + 90, y))
            y += 17
        y += 6

        # ── Controls ──
        _, py2 = y, pr.bottom - 16
        for label, start_y in [("CONTROLS", y)]:
            ch = self._cached_font(self.font_small, "CONTROLS", TITLE_COLOR)
            self.screen.blit(ch, (px, start_y))
            y2 = start_y + 22
            controls = [
                ("SPACE", "Play / Close report"),
                ("RIGHT", "Step"),
                ("R", "Reset"),
                ("TAB", "Switch mode"),
                ("V", "Toggle policy"),
                ("↑↓", "Scroll report"),
                ("+/-", "Speed"),
            ]
            for key, desc in controls:
                k = self._cached_font(self.font_tiny, key, TITLE_COLOR)
                d = self._cached_font(self.font_tiny, desc, DIM_TEXT)
                self.screen.blit(k, (px + 4, y2))
                self.screen.blit(d, (px + 62, y2))
                y2 += 17

    def _status_text(self):
        if self.mode == 'learning':
            if self.solver.converged:
                return "CONVERGED"
            return "LEARNING"
        if self.robot.done:
            return "GOAL REACHED"
        return "NAVIGATING"

    def _status_color(self):
        if (self.mode == 'learning' and self.solver.converged) or \
           (self.mode == 'execution' and self.robot.done):
            return SUCCESS_COLOR
        if self.mode == 'execution':
            return WARNING_COLOR
        return TEXT_COLOR

    # ── Update ────────────────────────────────────────────────

    def _update_value_range(self):
        vals = list(self.solver.values.values())
        if vals:
            self.vmin = min(vals)
            self.vmax = max(vals)

    def _step_learning(self):
        self.solver.step()
        self._update_value_range()
        if self.solver.converged:
            self.converged_flash = 1.0

    def _step_execution(self):
        if self.robot.done:
            self.playing = False
            self.showing_report = True
            return
        prev = self.robot.position
        intended, actual = self.robot.act_with_policy(self.solver.policy)
        if prev != self.robot.position:
            self.robot_from = prev
            self.robot_to = self.robot.position
            self.robot_anim_t = 0.0
            self.robot_animating = True
            self._spawn_trail(prev)
            self._update_facing(prev, self.robot.position)
            if self.robot.done:
                self._spawn_goal_burst(self.robot.position)
                self.celebration_active = True
                self.celebration_timer = 2.0
                self.showing_report = True

    def _update_facing(self, fr, to):
        dr = (to[0] - fr[0], to[1] - fr[1])
        for action, vec in ACTION_VECTORS.items():
            if vec == dr:
                self.target_facing = ACTION_ANGLES[action]
                break

    # ── Event handling ────────────────────────────────────────

    def _handle_key(self, key):
        if key == pygame.K_SPACE:
            if self.showing_report:
                self.showing_report = False
            else:
                self.playing = not self.playing
        elif key == pygame.K_UP:
            if self.showing_report:
                self.report_scroll = max(0, self.report_scroll - 1)
        elif key == pygame.K_DOWN:
            if self.showing_report:
                max_scroll = max(0, len(self.robot.action_history) - 8)
                self.report_scroll = min(max_scroll, self.report_scroll + 1)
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
            self.particles.clear()
            self.celebration_active = False
            self.showing_report = False
            self.report_scroll = 0
            self._clear_cache()
        elif key == pygame.K_v:
            self.show_policy = not self.show_policy
        elif key == pygame.K_TAB:
            if self.solver.converged:
                self.mode = 'execution' if self.mode == 'learning' else 'learning'
                self.robot.reset()
                self.playing = False
                self.particles.clear()
                self._clear_cache()
        elif key in (pygame.K_PLUS, pygame.K_EQUALS):
            self.delay = max(10, self.delay - 10)
        elif key == pygame.K_MINUS:
            self.delay = min(500, self.delay + 10)

    # ── Report ─────────────────────────────────────────────────

    def _draw_report(self):
        if not self.showing_report or not self.robot.done:
            return

        w, h = 520, 460
        x = (WINDOW_WIDTH - w) // 2
        y = (WINDOW_HEIGHT - h) // 2

        overlay = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.screen.blit(overlay, (0, 0))

        bg = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, (14, 14, 28), bg, border_radius=10)
        pygame.draw.rect(self.screen, (50, 55, 80), bg, 2, border_radius=10)

        cx = x + 20
        cy = y + 16

        title = self.font_large.render("ROBOT REPORT", True, SUCCESS_COLOR)
        self.screen.blit(title, (cx, cy))
        cy += 30

        pygame.draw.line(self.screen, (40, 44, 66),
                         (cx, cy), (x + w - 20, cy), 1)
        cy += 14

        # ── Stats ──
        stats_label = self.font_medium.render("STATS", True, TITLE_COLOR)
        self.screen.blit(stats_label, (cx, cy))
        cy += 24

        stats_data = [
            ("Total Steps", f"{self.robot.steps_taken}"),
            ("Total Reward", f"{self.robot.total_reward:.2f}"),
            ("Start", f"{self.env.start}"),
            ("Goal", f"{self.env.goal}"),
        ]
        for label, value in stats_data:
            lb = self.font_small.render(f"  {label}:", True, DIM_TEXT)
            vl = self.font_small.render(value, True, TEXT_COLOR)
            self.screen.blit(lb, (cx, cy))
            self.screen.blit(vl, (cx + 130, cy))
            cy += 20
        cy += 6

        # ── Action sequence (scrollable) ──
        seq_label = self.font_medium.render("MOVEMENT SEQUENCE", True, TITLE_COLOR)
        self.screen.blit(seq_label, (cx, cy))
        cy += 24

        actions = self.robot.action_history
        max_visible = 8
        start_idx = self.report_scroll
        visible = actions[start_idx:start_idx + max_visible]

        if len(actions) > max_visible:
            scroll_info = self.font_tiny.render(
                f"Showing {start_idx + 1}–{start_idx + len(visible)} of {len(actions)}  (↑↓ scroll)",
                True, DIM_TEXT)
            self.screen.blit(scroll_info, (cx + 200, cy - 20))

        seq_x = cx
        seq_y = cy
        col_w = (w - 60) // 2

        for idx, a in enumerate(visible):
            real_idx = start_idx + idx
            even = idx % 2 == 0

            col = 0 if even else 1
            row = idx // 2
            sx = seq_x + col * col_w
            sy = seq_y + row * 26

            if row >= 4:
                break

            step_text = self.font_tiny.render(
                f"#{a['step']:2d}  {str(a['from']):>6} → {str(a['to']):<6}  {a['intended'][:3].upper():>4}",
                True, TEXT_COLOR)
            self.screen.blit(step_text, (sx + 4, sy))
        cy += min(len(visible), 8) * 13 + 6

        # ── Legend ──
        cy = max(cy, y + h - 140)
        pygame.draw.line(self.screen, (40, 44, 66),
                         (cx, cy), (x + w - 20, cy), 1)
        cy += 12

        leg_label = self.font_medium.render("LEGEND", True, TITLE_COLOR)
        self.screen.blit(leg_label, (cx, cy))
        cy += 22

        legend_items = [
            ("  ➤ Arrows",
             "Optimal policy π(s) — best action to take from each cell to maximize long-term reward"),
            ("  ■ Colors",
             "State value V(s) — expected total discounted reward starting from that cell. Blue=low, Red=high"),
            ("  ● Numbered path",
             "Each step shows step# and action taken (e.g. 3:RIGHT). Green trail = path traveled"),
        ]
        for icon, desc in legend_items:
            lbl = self.font_tiny.render(icon, True, SUCCESS_COLOR)
            dsc = self.font_tiny.render(desc, True, DIM_TEXT)
            self.screen.blit(lbl, (cx + 4, cy))
            self.screen.blit(dsc, (cx + 110, cy))
            cy += 16

        cy = y + h - 30
        close = self.font_small.render("Press SPACE to close  ·  R to reset  ·  ↑↓ to scroll",
                                       True, DIM_TEXT)
        cr = close.get_rect(center=(x + w // 2, cy))
        self.screen.blit(close, cr)

    # ── Main loop ─────────────────────────────────────────────

    def run(self):
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            self.total_time += dt
            self.goal_pulse += dt * 2.5

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self._handle_key(event.key)

            # Animation updates
            if self.robot_animating:
                self.robot_anim_t += dt / self.robot_anim_duration
                self.walk_frame += dt * 6
                angle_diff = (self.target_facing - self.robot_facing) % 360
                if angle_diff > 180:
                    angle_diff -= 360
                self.robot_facing += angle_diff * dt * 10
                if self.robot_anim_t >= 1.0:
                    self.robot_anim_t = 1.0
                    self.robot_animating = False
                    self.robot.position = self.robot_to
                    self.robot_facing = self.target_facing
                    self.walk_frame = 0.0

            if self.celebration_active:
                self.celebration_timer -= dt
                if self.celebration_timer <= 0:
                    self.celebration_active = False

            if self.converged_flash > 0:
                self.converged_flash -= dt

            self._update_particles(dt)
            self._spawn_ambient_particles()

            if self.playing and not self.robot_animating:
                if self.mode == 'learning' and not self.solver.converged:
                    self._step_learning()
                elif self.mode == 'execution':
                    self._step_execution()
                pygame.time.wait(self.delay)

            # ── Render ────────────────────────────────────────
            self.screen.fill(BG_COLOR)
            self._draw_floor()

            if self.show_values:
                self._draw_value_heatmap()

            for i in range(self.env.size):
                for j in range(self.env.size):
                    pos = (i, j)
                    if pos in self.env.obstacles:
                        self._draw_obstacle(pos)

            self._draw_goal()
            self._draw_start()

            if self.show_values:
                for pos in self.env.get_states():
                    if not self.env.is_terminal(pos) and pos not in self.env.obstacles:
                        self._draw_value_label(pos)

            if self.show_policy:
                for pos in self.env.get_states():
                    if not self.env.is_terminal(pos):
                        self._draw_policy_arrow(pos)

            self._draw_path()
            self._draw_particles()
            self._draw_robot()
            self._draw_panel()

            if self.showing_report:
                self._draw_report()

            pygame.display.flip()

        pygame.quit()
