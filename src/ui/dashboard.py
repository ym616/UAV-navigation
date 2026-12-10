"""Interactive 1280x800 dark-mode Pygame + pygame_gui dashboard for 2D Gust-Aware Drone Battery Planner."""

from __future__ import annotations

import math
import threading
from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple

import numpy as np
import pygame
import pygame_gui
from pygame_gui.elements import UIButton, UIDropDownMenu, UIHorizontalSlider

from src.env.drone_env import DroneEnv
from src.env.physics import SIM_DT
from src.env.wind_sim import (
    CELL_HEIGHT,
    CELL_WIDTH,
    GRID_COLS,
    GRID_ROWS,
    WORLD_HEIGHT,
    WORLD_WIDTH,
)
from src.models.wind_predictor import DEFAULT_WEIGHTS_PATH, train_predictor
from src.planners.astar import world_to_cell
from src.rl.controller import (
    CONTROLLER_MODES,
    DEFAULT_RL_WEIGHTS_PATH,
    MODE_PREDICTIVE_RL,
    MODE_PURE_ASTAR,
    DroneController,
)

WINDOW_WIDTH: int = 1280
WINDOW_HEIGHT: int = 800
CANVAS_WIDTH: int = 880
SIDEBAR_WIDTH: int = 400

# Color palette (Tailwind Slate + Cyan + Emerald + Amber/Red)
BG_NAVY = (15, 23, 42)          # #0F172A
SIDEBAR_SLATE = (30, 41, 59)    # #1E293B
CARD_BG = (15, 23, 42)          # #0F172A
BORDER_SLATE = (51, 65, 85)     # #334155
GRID_LINE = (24, 35, 56)
OBSTACLE_FILL = (51, 65, 85)    # #334155
OBSTACLE_EDGE = (100, 116, 139) # #64748B

CYAN = (56, 189, 248)           # #38BDF8
CYAN_SOFT = (125, 211, 252)     # #7DD3FC
EMERALD = (52, 211, 153)        # #34D399
AMBER = (245, 158, 11)          # #F59E0B
RED = (239, 68, 68)             # #EF4444
TEXT_PRIMARY = (241, 245, 249)  # #F1F5F9
TEXT_MUTED = (148, 163, 184)    # #94A3B8

TOOL_MOVE_PINS = "Move Pins"
TOOL_INJECT_GUST = "Inject Gust"
TOOL_DRAW_WALL = "Draw Wall"


class DroneDashboard:
    """Split-screen interactive simulation canvas and control/telemetry sidebar."""

    def __init__(self, max_frames: Optional[int] = None) -> None:
        pygame.init()
        pygame.display.set_caption("2D Gust-Aware Drone Battery Planner")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()
        self.max_frames = max_frames

        theme_path = Path(__file__).parent / "theme.json"
        self.ui_manager = pygame_gui.UIManager(
            (WINDOW_WIDTH, WINDOW_HEIGHT),
            str(theme_path) if theme_path.exists() else None,
        )

        # Fonts
        self.font_lg = pygame.font.SysFont("menubar,consolas,monospace", 18, bold=True)
        self.font_md = pygame.font.SysFont("menubar,consolas,monospace", 14, bold=True)
        self.font_sm = pygame.font.SysFont("menubar,consolas,monospace", 12)
        self.font_xs = pygame.font.SysFont("menubar,consolas,monospace", 11)

        # Core simulation, planner, ML predictor, RL/PD controller
        self.env = DroneEnv(start_battery=100.0, max_steps=1200, auto_replan_interval=8)
        self.controller = DroneController(mode=MODE_PREDICTIVE_RL)
        self.obs, _ = self.env.reset(options={"keep_gusts": False})

        # Simulation loop state
        self.running: bool = True
        self.playing: bool = True
        self.sim_speed: float = 1.0
        self.sim_accumulator: float = 0.0
        self.anim_time: float = 0.0
        self.active_tool: str = TOOL_MOVE_PINS

        # Mouse drag interaction state
        self.dragging_gust: bool = False
        self.gust_drag_start: Optional[Tuple[int, int]] = None
        self.gust_drag_curr: Optional[Tuple[int, int]] = None
        self.dragging_wall: bool = False
        self.wall_paint_value: bool = True
        self.last_wall_cell: Optional[Tuple[int, int]] = None

        # Telemetry history (last 150 frames)
        self.power_history: Deque[float] = deque([0.0] * 150, maxlen=150)

        # Background training state
        self.training_predictor: bool = False
        self.status_banner: str = self._initial_status_banner()

        # Overlay alpha surfaces
        self.canvas_overlay = pygame.Surface((CANVAS_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)

        self._build_sidebar_ui()
        self._sync_tool_selection()

    def _initial_status_banner(self) -> str:
        pred_ok = self.env.wind_predictor.weights_loaded
        rl_ok = self.controller.rl_loaded
        if pred_ok and rl_ok:
            return "Ready: Wind CNN + PPO weights loaded"
        if pred_ok:
            return "Ready: Wind CNN loaded (PD+Wind active until PPO trained)"
        return "Ready: Persistence fallback (click Quick-Train Predictor)"

    def _build_sidebar_ui(self) -> None:
        sx = CANVAS_WIDTH + 16  # 896
        w_full = SIDEBAR_WIDTH - 32  # 368
        w_half = (w_full - 10) // 2  # 179
        w_third = (w_full - 16) // 3  # 117

        # Controller Dropdown
        self.ctrl_dropdown = UIDropDownMenu(
            options_list=list(CONTROLLER_MODES),
            starting_option=self.controller.mode,
            relative_rect=pygame.Rect(sx, 84, w_full, 32),
            manager=self.ui_manager,
        )

        # Mouse Tool Buttons (2x2)
        self.btn_move_pins = UIButton(
            relative_rect=pygame.Rect(sx, 164, w_half, 32),
            text=TOOL_MOVE_PINS,
            manager=self.ui_manager,
        )
        self.btn_inject_gust = UIButton(
            relative_rect=pygame.Rect(sx + w_half + 10, 164, w_half, 32),
            text=TOOL_INJECT_GUST,
            manager=self.ui_manager,
        )
        self.btn_draw_wall = UIButton(
            relative_rect=pygame.Rect(sx, 202, w_half, 32),
            text=TOOL_DRAW_WALL,
            manager=self.ui_manager,
        )
        self.btn_clear_map = UIButton(
            relative_rect=pygame.Rect(sx + w_half + 10, 202, w_half, 32),
            text="Clear Map",
            manager=self.ui_manager,
            object_id="#danger_button",
        )

        # Sliders
        self.slider_wind = UIHorizontalSlider(
            relative_rect=pygame.Rect(sx, 284, w_full, 22),
            start_value=self.env.wind_field.wind_multiplier,
            value_range=(0.0, 2.5),
            manager=self.ui_manager,
            click_increment=0.05,
        )
        self.slider_battery = UIHorizontalSlider(
            relative_rect=pygame.Rect(sx, 332, w_full, 22),
            start_value=self.env.start_battery,
            value_range=(20.0, 100.0),
            manager=self.ui_manager,
            click_increment=5.0,
        )
        self.slider_speed = UIHorizontalSlider(
            relative_rect=pygame.Rect(sx, 380, w_full, 22),
            start_value=self.sim_speed,
            value_range=(0.5, 3.0),
            manager=self.ui_manager,
            click_increment=0.1,
        )

        # Action Buttons
        self.btn_play_pause = UIButton(
            relative_rect=pygame.Rect(sx, 432, w_third, 34),
            text="Pause",
            manager=self.ui_manager,
        )
        self.btn_step = UIButton(
            relative_rect=pygame.Rect(sx + w_third + 8, 432, w_third, 34),
            text="Step",
            manager=self.ui_manager,
        )
        self.btn_reset = UIButton(
            relative_rect=pygame.Rect(sx + 2 * (w_third + 8), 432, w_full - 2 * (w_third + 8), 34),
            text="Reset",
            manager=self.ui_manager,
        )

        self.btn_train_pred = UIButton(
            relative_rect=pygame.Rect(sx, 472, w_half, 34),
            text="Quick-Train Predictor",
            manager=self.ui_manager,
        )
        self.btn_load_rl = UIButton(
            relative_rect=pygame.Rect(sx + w_half + 10, 472, w_half, 34),
            text="Load RL Weights",
            manager=self.ui_manager,
        )

    def _sync_tool_selection(self) -> None:
        for btn, name in (
            (self.btn_move_pins, TOOL_MOVE_PINS),
            (self.btn_inject_gust, TOOL_INJECT_GUST),
            (self.btn_draw_wall, TOOL_DRAW_WALL),
        ):
            if self.active_tool == name:
                btn.select()
            else:
                btn.unselect()

    def _reset_simulation(self, keep_gusts: bool = True) -> None:
        self.obs, _ = self.env.reset(options={"keep_gusts": keep_gusts})
        self.controller.reset()
        self.power_history = deque([0.0] * 150, maxlen=150)
        self.sim_accumulator = 0.0

    def _step_simulation(self) -> None:
        if self.env.status != "running":
            return
        action = self.controller.act(self.obs)
        self.obs, _, terminated, truncated, info = self.env.step(action)
        self.power_history.append(float(info["power_w"]))
        if terminated or truncated:
            self.playing = False
            self.btn_play_pause.set_text("Play")

    def _launch_quick_train_predictor(self) -> None:
        if self.training_predictor:
            return
        self.training_predictor = True
        self.btn_train_pred.disable()
        self.status_banner = "Training Wind CNN (3000 steps)..."

        def _worker() -> None:
            try:
                mse = train_predictor(steps=3000, save_path=DEFAULT_WEIGHTS_PATH, verbose=False)
                self.env.wind_predictor.load_weights(DEFAULT_WEIGHTS_PATH)
                self.env.replan()
                self.status_banner = f"Predictor trained! Train MSE: {mse:.1f}"
            except Exception as exc:
                self.status_banner = f"Predictor train failed: {exc}"
            finally:
                self.training_predictor = False
                self.btn_train_pred.enable()

        threading.Thread(target=_worker, daemon=True).start()

    def _handle_canvas_mouse_down(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        if mx >= CANVAS_WIDTH or my >= WINDOW_HEIGHT:
            return

        if self.active_tool == TOOL_MOVE_PINS:
            if event.button == 1:
                if self.env.set_goal_pos(mx, my):
                    self.status_banner = f"Goal moved to ({mx}, {my}) — A* replanned"
                else:
                    self.status_banner = "Cannot place Goal inside No-Fly cell"
            elif event.button == 3:
                reset_drone = (self.env.step_count == 0) or (self.env.status != "running")
                if self.env.set_start_pos(mx, my, reset_drone_to_start=reset_drone):
                    self.status_banner = f"Launch Pad moved to ({mx}, {my}) — A* replanned"
                else:
                    self.status_banner = "Cannot place Launch Pad inside No-Fly cell"

        elif self.active_tool == TOOL_INJECT_GUST and event.button == 1:
            self.dragging_gust = True
            self.gust_drag_start = (mx, my)
            self.gust_drag_curr = (mx, my)

        elif self.active_tool == TOOL_DRAW_WALL and event.button == 1:
            self.dragging_wall = True
            col, row = world_to_cell(mx, my)
            self.wall_paint_value = not bool(self.env.obstacles[row, col])
            self.env.set_obstacle_cell(col, row, self.wall_paint_value)
            self.last_wall_cell = (col, row)
            self.env.replan()

    def _handle_canvas_mouse_motion(self, event: pygame.event.Event) -> None:
        mx, my = event.pos
        cx = int(np.clip(mx, 0, CANVAS_WIDTH - 1))
        cy = int(np.clip(my, 0, WINDOW_HEIGHT - 1))

        if self.dragging_gust:
            self.gust_drag_curr = (cx, cy)

        if self.dragging_wall:
            col, row = world_to_cell(cx, cy)
            if (col, row) != self.last_wall_cell:
                self.env.set_obstacle_cell(col, row, self.wall_paint_value)
                self.last_wall_cell = (col, row)
                self.env.replan()

    def _handle_canvas_mouse_up(self, event: pygame.event.Event) -> None:
        if event.button == 1 and self.dragging_gust and self.gust_drag_start is not None:
            sx, sy = self.gust_drag_start
            ex, ey = self.gust_drag_curr if self.gust_drag_curr is not None else (sx, sy)
            dx, dy = ex - sx, ey - sy
            dist = float(math.hypot(dx, dy))
            radius = max(75.0, min(190.0, dist if dist > 18.0 else 85.0))
            self.env.wind_field.add_gust(
                x=float(sx),
                y=float(sy),
                radius=radius,
                strength=165.0,
                dir_x=float(dx),
                dir_y=float(dy),
                spin=1.0 if (dx >= 0) else -1.0,
            )
            self.env._update_wind_prediction(force_reset=True)
            self.env.replan(force=True)
            self.status_banner = f"Storm gust injected at ({sx}, {sy}) — rerouting!"
            self.dragging_gust = False
            self.gust_drag_start = None
            self.gust_drag_curr = None

        if event.button == 1 and self.dragging_wall:
            self.dragging_wall = False
            self.last_wall_cell = None

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    if self.env.status != "running" and not self.playing:
                        self._reset_simulation(keep_gusts=True)
                    self.playing = not self.playing
                    self.btn_play_pause.set_text("Pause" if self.playing else "Play")
                elif event.key == pygame.K_r:
                    self._reset_simulation(keep_gusts=True)
                    self.playing = True
                    self.btn_play_pause.set_text("Pause")
                    self.status_banner = "Simulation reset to Launch Pad"
                elif event.key == pygame.K_s:
                    self.playing = False
                    self.btn_play_pause.set_text("Play")
                    self._step_simulation()
                elif event.key == pygame.K_1:
                    self.active_tool = TOOL_MOVE_PINS
                    self._sync_tool_selection()
                elif event.key == pygame.K_2:
                    self.active_tool = TOOL_INJECT_GUST
                    self._sync_tool_selection()
                elif event.key == pygame.K_3:
                    self.active_tool = TOOL_DRAW_WALL
                    self._sync_tool_selection()

            # Let pygame_gui consume sidebar interactions first
            consumed = self.ui_manager.process_events(event)

            if event.type == pygame_gui.UI_DROP_DOWN_MENU_CHANGED:
                if event.ui_element == self.ctrl_dropdown:
                    mode = event.text
                    self.controller.set_mode(mode)
                    self.env.set_pure_astar(mode == MODE_PURE_ASTAR)
                    self.status_banner = f"Controller: {mode}"

            elif event.type == pygame_gui.UI_BUTTON_PRESSED:
                if event.ui_element == self.btn_move_pins:
                    self.active_tool = TOOL_MOVE_PINS
                    self._sync_tool_selection()
                elif event.ui_element == self.btn_inject_gust:
                    self.active_tool = TOOL_INJECT_GUST
                    self._sync_tool_selection()
                elif event.ui_element == self.btn_draw_wall:
                    self.active_tool = TOOL_DRAW_WALL
                    self._sync_tool_selection()
                elif event.ui_element == self.btn_clear_map:
                    self.env.clear_map()
                    self.status_banner = "Cleared walls & storm gusts"
                elif event.ui_element == self.btn_play_pause:
                    if self.env.status != "running" and not self.playing:
                        self._reset_simulation(keep_gusts=True)
                    self.playing = not self.playing
                    self.btn_play_pause.set_text("Pause" if self.playing else "Play")
                elif event.ui_element == self.btn_step:
                    self.playing = False
                    self.btn_play_pause.set_text("Play")
                    self._step_simulation()
                elif event.ui_element == self.btn_reset:
                    self._reset_simulation(keep_gusts=True)
                    self.playing = True
                    self.btn_play_pause.set_text("Pause")
                    self.status_banner = "Simulation reset to Launch Pad"
                elif event.ui_element == self.btn_train_pred:
                    self._launch_quick_train_predictor()
                elif event.ui_element == self.btn_load_rl:
                    if self.controller.load_rl_weights(DEFAULT_RL_WEIGHTS_PATH):
                        self.controller.set_mode(MODE_PREDICTIVE_RL)
                        self.env.set_pure_astar(False)
                        self.status_banner = "Loaded PPO weights (weights/ppo_drone.zip)"
                    else:
                        self.status_banner = "No weights/ppo_drone.zip — run train_rl.py"

            elif event.type == pygame_gui.UI_HORIZONTAL_SLIDER_MOVED:
                if event.ui_element == self.slider_wind:
                    self.env.wind_field.set_multiplier(float(event.value))
                    self.env._update_wind_prediction(force_reset=False)
                    self.env.replan()
                elif event.ui_element == self.slider_battery:
                    self.env.set_start_battery(float(event.value))
                    if self.env.step_count == 0:
                        self.env.battery_soc = self.env.start_battery
                elif event.ui_element == self.slider_speed:
                    self.sim_speed = float(event.value)

            # Canvas mouse events (only when not interacting inside sidebar or dropdown)
            if not consumed:
                if event.type == pygame.MOUSEBUTTONDOWN:
                    self._handle_canvas_mouse_down(event)
                elif event.type == pygame.MOUSEMOTION:
                    self._handle_canvas_mouse_motion(event)
                elif event.type == pygame.MOUSEBUTTONUP:
                    self._handle_canvas_mouse_up(event)

    # ------------------------------------------------------------------
    # Rendering: Left Simulation Canvas (880x800)
    # ------------------------------------------------------------------

    def _draw_canvas(self) -> None:
        canvas_rect = pygame.Rect(0, 0, CANVAS_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, BG_NAVY, canvas_rect)
        self.canvas_overlay.fill((0, 0, 0, 0))

        # 1. Subtle 20x20 grid lines
        for c in range(1, GRID_COLS):
            x = int(c * CELL_WIDTH)
            pygame.draw.line(self.screen, GRID_LINE, (x, 0), (x, WINDOW_HEIGHT), 1)
        for r in range(1, GRID_ROWS):
            y = int(r * CELL_HEIGHT)
            pygame.draw.line(self.screen, GRID_LINE, (0, y), (CANVAS_WIDTH, y), 1)

        # 2. Static No-Fly Obstacle Cells
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if self.env.obstacles[r, c]:
                    rx = int(c * CELL_WIDTH)
                    ry = int(r * CELL_HEIGHT)
                    rect = pygame.Rect(rx + 1, ry + 1, int(CELL_WIDTH) - 2, int(CELL_HEIGHT) - 2)
                    pygame.draw.rect(self.screen, OBSTACLE_FILL, rect, border_radius=4)
                    pygame.draw.rect(self.screen, OBSTACLE_EDGE, rect, width=1, border_radius=4)
                    pygame.draw.line(self.screen, (71, 85, 105), (rx + 6, ry + 6), (rx + int(CELL_WIDTH) - 6, ry + int(CELL_HEIGHT) - 6), 1)
                    pygame.draw.line(self.screen, (71, 85, 105), (rx + int(CELL_WIDTH) - 6, ry + 6), (rx + 6, ry + int(CELL_HEIGHT) - 6), 1)

        # 3. Storm Gust Zones (Amber/Red radial glow + animated swirling arcs)
        for g in self.env.wind_field.gusts:
            gx, gy, rad = int(g.x), int(g.y), int(g.radius)
            for frac, alpha, col in ((1.0, 28, AMBER), (0.68, 42, AMBER), (0.36, 60, RED)):
                pygame.draw.circle(self.canvas_overlay, (*col, alpha), (gx, gy), max(4, int(rad * frac)))
            # Swirling animated arcs
            spin_phase = self.anim_time * 2.6 * g.spin
            for ring_scale, arc_color in ((0.88, (*AMBER, 150)), (0.55, (*RED, 175))):
                rr = max(8, int(rad * ring_scale))
                arc_rect = pygame.Rect(gx - rr, gy - rr, 2 * rr, 2 * rr)
                for k in range(3):
                    a0 = spin_phase + k * (2.0 * math.pi / 3.0)
                    pygame.draw.arc(self.canvas_overlay, arc_color, arc_rect, a0, a0 + 1.15, 2)

        # 4. Wind Vector Field: Faint dashed = predicted wind, Solid = actual wind
        grid_x, grid_y = self.env.wind_field.get_grid_centers()
        actual_grid = self.env.wind_field.get_grid_snapshot()
        pred_grid = self.env.predicted_winds[0] if self.env.predicted_winds is not None else actual_grid

        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                cx = float(grid_x[r, c])
                cy = float(grid_y[r, c])

                # Faint dashed predicted wind arrow
                pwx, pwy = float(pred_grid[r, c, 0]), float(pred_grid[r, c, 1])
                pmag = math.hypot(pwx, pwy)
                if pmag > 3.0:
                    plen = min(22.0, 4.0 + pmag * 0.14)
                    ux, uy = pwx / pmag, pwy / pmag
                    ex, ey = cx + ux * plen, cy + uy * plen
                    self._draw_dashed_arrow(self.canvas_overlay, (cx, cy), (ex, ey), (*CYAN_SOFT, 85))

                # Solid animated actual wind arrow
                wx, wy = float(actual_grid[r, c, 0]), float(actual_grid[r, c, 1])
                wmag = math.hypot(wx, wy)
                if wmag > 3.0:
                    pulse = 0.88 + 0.12 * math.sin(self.anim_time * 4.0 + 0.35 * (c + r))
                    wlen = min(21.0, (4.0 + wmag * 0.14) * pulse)
                    ux, uy = wx / wmag, wy / wmag
                    ex, ey = cx + ux * wlen, cy + uy * wlen
                    col = self._wind_color(wmag)
                    self._draw_solid_arrow(self.screen, (cx, cy), (ex, ey), col)

        # Composite translucent overlays onto main screen
        self.screen.blit(self.canvas_overlay, (0, 0))

        # 5. Faint Dashed Pure A* Ghost Path (when in predictive mode)
        if not self.env.pure_astar:
            ghost_wps = self.env.planner.plan(
                start_pos=(self.env.x, self.env.y),
                goal_pos=self.env.goal_pos,
                obstacles=self.env.obstacles,
                predicted_winds=None,
                pure_astar=True,
            )
            ghost_pts = [(self.env.x, self.env.y)] + list(ghost_wps)
            if len(ghost_pts) >= 2:
                ghost_surf = pygame.Surface((CANVAS_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
                for i in range(len(ghost_pts) - 1):
                    p1, p2 = ghost_pts[i], ghost_pts[i + 1]
                    seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    if seg_len < 2.0:
                        continue
                    n_dashes = max(1, int(seg_len / 14.0))
                    for d in range(0, n_dashes, 2):
                        t0 = d / n_dashes
                        t1 = min(1.0, (d + 1) / n_dashes)
                        a = (int(p1[0] + (p2[0] - p1[0]) * t0), int(p1[1] + (p2[1] - p1[1]) * t0))
                        b = (int(p1[0] + (p2[0] - p1[0]) * t1), int(p1[1] + (p2[1] - p1[1]) * t1))
                        pygame.draw.line(ghost_surf, (148, 163, 184, 95), a, b, 1)
                self.screen.blit(ghost_surf, (0, 0))

        # 6. Glowing Cyan A* Path (#38BDF8)
        path_pts = [(self.env.x, self.env.y)] + list(self.env.waypoints[self.env.waypoint_idx :])
        if len(path_pts) >= 2:
            glow_surf = pygame.Surface((CANVAS_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
            int_pts = [(int(px), int(py)) for px, py in path_pts]
            pygame.draw.lines(glow_surf, (*CYAN, 45), False, int_pts, 8)
            pygame.draw.lines(glow_surf, (*CYAN, 105), False, int_pts, 4)
            self.screen.blit(glow_surf, (0, 0))
            pygame.draw.lines(self.screen, CYAN, False, int_pts, 2)
            for px, py in int_pts[1:-1]:
                pygame.draw.circle(self.screen, CYAN_SOFT, (px, py), 3)

        # 6. Emerald Drone Trail (#34D399)
        if len(self.env.trail) >= 2:
            trail_pts = [(int(px), int(py)) for px, py in self.env.trail]
            pygame.draw.lines(self.screen, EMERALD, False, trail_pts, 2)

        # 7. Launch Pad & Goal Pin
        self._draw_launch_pad(self.env.start_pos)
        self._draw_goal_pin(self.env.goal_pos)

        # 8. Drone + Circular Battery Ring
        self._draw_drone()

        # 9. Gust Drag Preview
        if self.dragging_gust and self.gust_drag_start and self.gust_drag_curr:
            sx, sy = self.gust_drag_start
            ex, ey = self.gust_drag_curr
            dist = math.hypot(ex - sx, ey - sy)
            rad = int(max(75.0, min(190.0, dist if dist > 18.0 else 85.0)))
            pygame.draw.circle(self.screen, AMBER, (sx, sy), rad, 2)
            if dist > 8.0:
                self._draw_solid_arrow(self.screen, (sx, sy), (ex, ey), RED, head_len=8.0, width=2)

        # 10. Top-left Status & Hint HUD Pill
        self._draw_canvas_hud()

    @staticmethod
    def _wind_color(speed: float) -> Tuple[int, int, int]:
        if speed > 130.0:
            return RED
        if speed > 78.0:
            return AMBER
        if speed > 45.0:
            return (72, 136, 196)
        return (56, 86, 128)

    @staticmethod
    def _draw_solid_arrow(
        surface: pygame.Surface,
        start: Tuple[float, float],
        end: Tuple[float, float],
        color: Tuple[int, ...],
        head_len: float = 5.0,
        width: int = 1,
    ) -> None:
        sx, sy = start
        ex, ey = end
        pygame.draw.line(surface, color, (int(sx), int(sy)), (int(ex), int(ey)), width)
        ang = math.atan2(ey - sy, ex - sx)
        a1 = ang + 2.55
        a2 = ang - 2.55
        p1 = (int(ex + head_len * math.cos(a1)), int(ey + head_len * math.sin(a1)))
        p2 = (int(ex + head_len * math.cos(a2)), int(ey + head_len * math.sin(a2)))
        pygame.draw.line(surface, color, (int(ex), int(ey)), p1, width)
        pygame.draw.line(surface, color, (int(ex), int(ey)), p2, width)

    @staticmethod
    def _draw_dashed_arrow(
        surface: pygame.Surface,
        start: Tuple[float, float],
        end: Tuple[float, float],
        color: Tuple[int, int, int, int],
    ) -> None:
        sx, sy = start
        ex, ey = end
        dx, dy = ex - sx, ey - sy
        length = math.hypot(dx, dy)
        if length < 2.0:
            return
        ux, uy = dx / length, dy / length
        # Two short dashes along vector
        p1_end = (sx + ux * length * 0.42, sy + uy * length * 0.42)
        p2_start = (sx + ux * length * 0.58, sy + uy * length * 0.58)
        pygame.draw.line(surface, color, (int(sx), int(sy)), (int(p1_end[0]), int(p1_end[1])), 1)
        pygame.draw.line(surface, color, (int(p2_start[0]), int(p2_start[1])), (int(ex), int(ey)), 1)

    def _draw_launch_pad(self, pos: Tuple[float, float]) -> None:
        px, py = int(pos[0]), int(pos[1])
        pygame.draw.circle(self.screen, (16, 185, 129), (px, py), 15, 2)
        pygame.draw.circle(self.screen, (6, 95, 70), (px, py), 9)
        lbl = self.font_xs.render("START", True, EMERALD)
        self.screen.blit(lbl, (px - lbl.get_width() // 2, py + 17))

    def _draw_goal_pin(self, pos: Tuple[float, float]) -> None:
        gx, gy = int(pos[0]), int(pos[1])
        pulse_r = 16 + int(3.0 * math.sin(self.anim_time * 4.5))
        pygame.draw.circle(self.screen, CYAN, (gx, gy), pulse_r, 1)
        pygame.draw.circle(self.screen, CYAN, (gx, gy), 10, 2)
        pygame.draw.circle(self.screen, TEXT_PRIMARY, (gx, gy), 4)
        lbl = self.font_xs.render("GOAL", True, CYAN)
        self.screen.blit(lbl, (gx - lbl.get_width() // 2, gy + 18))

    def _draw_drone(self) -> None:
        dx, dy = int(self.env.x), int(self.env.y)
        soc = self.env.battery_soc

        # Circular battery ring around drone
        ring_r = 21
        ring_rect = pygame.Rect(dx - ring_r, dy - ring_r, 2 * ring_r, 2 * ring_r)
        pygame.draw.circle(self.screen, (30, 41, 59), (dx, dy), ring_r, 3)
        if soc > 0.5:
            ring_col = EMERALD if soc > 50.0 else (AMBER if soc > 20.0 else RED)
            span_rad = 2.0 * math.pi * (soc / 100.0)
            start_ang = math.pi / 2.0
            pygame.draw.arc(self.screen, ring_col, ring_rect, start_ang - span_rad, start_ang, 4)

        # Heading orientation (prefer velocity, fallback toward active waypoint)
        speed = math.hypot(self.env.vx, self.env.vy)
        if speed > 8.0:
            ang = math.atan2(self.env.vy, self.env.vx)
        else:
            wpx, wpy = self.env.get_active_waypoint()
            ang = math.atan2(wpy - self.env.y, wpx - self.env.x)

        # Sleek chevron drone body
        nose = (dx + 12 * math.cos(ang), dy + 12 * math.sin(ang))
        left_wing = (dx + 10 * math.cos(ang + 2.45), dy + 10 * math.sin(ang + 2.45))
        tail = (dx + 4 * math.cos(ang + math.pi), dy + 4 * math.sin(ang + math.pi))
        right_wing = (dx + 10 * math.cos(ang - 2.45), dy + 10 * math.sin(ang - 2.45))
        poly = [(int(p[0]), int(p[1])) for p in (nose, left_wing, tail, right_wing)]
        pygame.draw.polygon(self.screen, TEXT_PRIMARY, poly)
        pygame.draw.polygon(self.screen, CYAN, poly, 2)

    def _draw_canvas_hud(self) -> None:
        status_map = {
            "running": ("FLIGHT ACTIVE" if self.playing else "PAUSED", EMERALD if self.playing else AMBER),
            "goal_reached": ("GOAL REACHED", CYAN),
            "collision": ("NO-FLY COLLISION", RED),
            "battery_empty": ("BATTERY DEPLETED", RED),
            "timeout": ("MAX STEPS REACHED", AMBER),
        }
        st_label, st_col = status_map.get(self.env.status, (self.env.status.upper(), TEXT_PRIMARY))

        hints = {
            TOOL_MOVE_PINS: "L-Click: Move Goal  |  R-Click: Move Start",
            TOOL_INJECT_GUST: "Click & Drag: Spawn Swirling Storm Gust",
            TOOL_DRAW_WALL: "Click & Drag: Toggle No-Fly Cells",
        }
        hint = hints.get(self.active_tool, "")

        pill = pygame.Surface((475, 28), pygame.SRCALPHA)
        pygame.draw.rect(pill, (15, 23, 42, 210), pill.get_rect(), border_radius=6)
        pygame.draw.rect(pill, (*BORDER_SLATE, 220), pill.get_rect(), width=1, border_radius=6)
        self.screen.blit(pill, (12, 12))

        pygame.draw.circle(self.screen, st_col, (26, 26), 5)
        st_surf = self.font_xs.render(f"{st_label}   •   {hint}", True, TEXT_PRIMARY)
        self.screen.blit(st_surf, (38, 19))

        # Legend bottom-left
        leg = pygame.Surface((330, 24), pygame.SRCALPHA)
        pygame.draw.rect(leg, (15, 23, 42, 195), leg.get_rect(), border_radius=6)
        self.screen.blit(leg, (12, WINDOW_HEIGHT - 34))
        leg_surf = self.font_xs.render("Solid Arrow: Actual Wind   |   Dashed: ML Forecast", True, TEXT_MUTED)
        self.screen.blit(leg_surf, (22, WINDOW_HEIGHT - 28))

    # ------------------------------------------------------------------
    # Rendering: Right Control & Telemetry Sidebar (400x800)
    # ------------------------------------------------------------------

    def _draw_sidebar(self) -> None:
        sidebar_rect = pygame.Rect(CANVAS_WIDTH, 0, SIDEBAR_WIDTH, WINDOW_HEIGHT)
        pygame.draw.rect(self.screen, SIDEBAR_SLATE, sidebar_rect)
        pygame.draw.line(self.screen, BORDER_SLATE, (CANVAS_WIDTH, 0), (CANVAS_WIDTH, WINDOW_HEIGHT), 2)

        sx = CANVAS_WIDTH + 16
        w_full = SIDEBAR_WIDTH - 32

        # Header
        self.screen.blit(self.font_lg.render("2D GUST-AWARE DRONE", True, TEXT_PRIMARY), (sx, 14))
        self.screen.blit(self.font_xs.render("Battery-Optimal A*  |  Wind CNN  |  PPO", True, CYAN), (sx, 38))
        pygame.draw.line(self.screen, BORDER_SLATE, (sx, 58), (sx + w_full, 58), 1)

        # Section headers
        self.screen.blit(self.font_xs.render("CONTROLLER", True, TEXT_MUTED), (sx, 66))

        # PPO active status line below dropdown
        if self.controller.mode == MODE_PREDICTIVE_RL:
            if self.controller.using_ppo_now():
                rl_txt, rl_col = "PPO Policy: ACTIVE (weights/ppo_drone.zip)", EMERALD
            else:
                rl_txt, rl_col = "PPO Policy: Fallback PD+Wind (Not loaded)", AMBER
        elif self.controller.mode == MODE_PURE_ASTAR:
            rl_txt, rl_col = "Mode: Ignores wind forecast & drag feedforward", TEXT_MUTED
        else:
            rl_txt, rl_col = "Mode: ML-predicted A* + PD wind feedforward", CYAN_SOFT
        self.screen.blit(self.font_xs.render(rl_txt, True, rl_col), (sx, 122))

        self.screen.blit(self.font_xs.render("MOUSE TOOL", True, TEXT_MUTED), (sx, 146))
        self.screen.blit(self.font_xs.render("PARAMETERS", True, TEXT_MUTED), (sx, 248))

        # Slider labels + live values
        self._draw_slider_header("Wind Multiplier", f"{self.slider_wind.get_current_value():.2f}x", sx, 266, w_full)
        self._draw_slider_header("Start Battery", f"{self.slider_battery.get_current_value():.0f}%", sx, 314, w_full)
        self._draw_slider_header("Sim Speed", f"{self.slider_speed.get_current_value():.1f}x", sx, 362, w_full)

        self.screen.blit(self.font_xs.render("CONTROLS", True, TEXT_MUTED), (sx, 414))
        self.screen.blit(self.font_xs.render("LIVE TELEMETRY", True, TEXT_MUTED), (sx, 518))

        # Telemetry 2x2 Cards
        tel = self.env.get_telemetry()
        w_half = (w_full - 10) // 2
        bat_pct = tel["battery_soc"]
        bat_col = EMERALD if bat_pct > 50.0 else (AMBER if bat_pct > 20.0 else RED)

        self._draw_metric_card(sx, 536, w_half, 48, "Battery %", f"{bat_pct:.1f}%", bat_col)
        self._draw_metric_card(sx + w_half + 10, 536, w_half, 48, "Power Draw (W)", f"{tel['power_w']:.1f} W", CYAN)
        self._draw_metric_card(sx, 590, w_half, 48, "Predictor MSE", f"{tel['predictor_mse']:.2f}", CYAN_SOFT)
        self._draw_metric_card(
            sx + w_half + 10,
            590,
            w_half,
            48,
            "Energy Used",
            f"{tel['energy_used_j']:.0f} J ({tel['energy_used_pct']:.1f}%)",
            AMBER,
        )

        # Rolling Power Draw Sparkline (150 frames)
        self.screen.blit(self.font_xs.render("POWER DRAW (LAST 150 FRAMES)", True, TEXT_MUTED), (sx, 646))
        self._draw_sparkline(pygame.Rect(sx, 664, w_full, 108))

        # Footer status banner
        self.screen.blit(self.font_xs.render(self.status_banner[:54], True, TEXT_MUTED), (sx, 778))

    def _draw_slider_header(self, label: str, value_str: str, x: int, y: int, width: int) -> None:
        self.screen.blit(self.font_xs.render(label, True, TEXT_PRIMARY), (x, y))
        val_surf = self.font_xs.render(value_str, True, CYAN)
        self.screen.blit(val_surf, (x + width - val_surf.get_width(), y))

    def _draw_metric_card(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        value: str,
        val_color: Tuple[int, int, int],
    ) -> None:
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, CARD_BG, rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SLATE, rect, width=1, border_radius=6)
        self.screen.blit(self.font_xs.render(title, True, TEXT_MUTED), (x + 10, y + 6))
        self.screen.blit(self.font_md.render(value, True, val_color), (x + 10, y + 24))

    def _draw_sparkline(self, rect: pygame.Rect) -> None:
        pygame.draw.rect(self.screen, CARD_BG, rect, border_radius=6)
        pygame.draw.rect(self.screen, BORDER_SLATE, rect, width=1, border_radius=6)

        vals = list(self.power_history)
        y_max = max(350.0, max(vals) * 1.15)
        y_min = 0.0

        pad_x, pad_y = 8, 10
        inner_w = rect.width - 2 * pad_x
        inner_h = rect.height - 2 * pad_y

        # Reference horizontal grid lines (100W, 300W, 500W)
        for ref_w in (100.0, 300.0, 500.0):
            if ref_w < y_max:
                ry = rect.bottom - pad_y - int(((ref_w - y_min) / (y_max - y_min)) * inner_h)
                pygame.draw.line(self.screen, (30, 41, 59), (rect.left + pad_x, ry), (rect.right - pad_x, ry), 1)
                lbl = self.font_xs.render(f"{int(ref_w)}W", True, (71, 85, 105))
                self.screen.blit(lbl, (rect.left + pad_x + 2, ry - 12))

        pts = []
        n = len(vals)
        for idx, v in enumerate(vals):
            px = rect.left + pad_x + int((idx / max(1, n - 1)) * inner_w)
            norm = (v - y_min) / max(1e-6, y_max - y_min)
            py = rect.bottom - pad_y - int(np.clip(norm, 0.0, 1.0) * inner_h)
            pts.append((px, py))

        if len(pts) >= 2:
            # Translucent area fill under curve
            fill_surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            local_pts = [(px - rect.left, py - rect.top) for px, py in pts]
            poly = [(local_pts[0][0], rect.height - pad_y)] + local_pts + [(local_pts[-1][0], rect.height - pad_y)]
            pygame.draw.polygon(fill_surf, (*CYAN, 40), poly)
            self.screen.blit(fill_surf, rect.topleft)

            pygame.draw.lines(self.screen, CYAN, False, pts, 2)
            pygame.draw.circle(self.screen, EMERALD, pts[-1], 3)

    # ------------------------------------------------------------------
    # Main Event & Render Loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        frame_count = 0
        try:
            while self.running:
                dt_real = self.clock.tick(60) / 1000.0
                dt_real = min(dt_real, 0.05)
                self.anim_time += dt_real

                self._handle_events()
                self.ui_manager.update(dt_real)

                if self.playing and self.env.status == "running":
                    self.sim_accumulator += dt_real * self.sim_speed
                    # Step physics at fixed SIM_DT intervals
                    max_substeps = 6
                    substeps = 0
                    while self.sim_accumulator >= SIM_DT and substeps < max_substeps:
                        self._step_simulation()
                        self.sim_accumulator -= SIM_DT
                        substeps += 1

                self._draw_canvas()
                self._draw_sidebar()
                self.ui_manager.draw_ui(self.screen)
                pygame.display.flip()

                frame_count += 1
                if self.max_frames is not None and frame_count >= self.max_frames:
                    self.running = False
        finally:
            pygame.quit()
