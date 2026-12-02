"""8-connected weighted 2D A* planner minimizing predicted battery energy burn."""

from __future__ import annotations

import heapq
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.env.physics import CRUISE_SPEED, P_HOVER, estimate_edge_energy
from src.env.wind_sim import CELL_HEIGHT, CELL_WIDTH, GRID_COLS, GRID_ROWS
from src.models.wind_predictor import SNAPSHOT_DT

GridCoord = Tuple[int, int]  # (col, row)
WorldPoint = Tuple[float, float]  # (x, y)

# 8-connected neighbor offsets: (dc, dr)
_NEIGHBORS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


def world_to_cell(x: float, y: float) -> GridCoord:
    """Convert continuous world coordinates (x, y) to clamped (col, row) indices."""
    col = int(np.clip(x / CELL_WIDTH, 0, GRID_COLS - 1))
    row = int(np.clip(y / CELL_HEIGHT, 0, GRID_ROWS - 1))
    return col, row


def cell_to_world(col: int, row: int) -> WorldPoint:
    """Convert (col, row) indices to cell center world coordinates (x, y)."""
    return ((col + 0.5) * CELL_WIDTH, (row + 0.5) * CELL_HEIGHT)


def _find_nearest_free_cell(cell: GridCoord, obstacles: np.ndarray) -> Optional[GridCoord]:
    """BFS to find nearest non-obstacle cell if start/goal lands inside a wall."""
    c0, r0 = cell
    if not obstacles[r0, c0]:
        return cell
    visited = {(c0, r0)}
    queue = [(c0, r0)]
    while queue:
        c, r = queue.pop(0)
        for dc, dr in _NEIGHBORS:
            nc, nr = c + dc, r + dr
            if 0 <= nc < GRID_COLS and 0 <= nr < GRID_ROWS and (nc, nr) not in visited:
                if not obstacles[nr, nc]:
                    return (nc, nr)
                visited.add((nc, nr))
                queue.append((nc, nr))
    return None


class AStarPlanner:
    """Weighted 8-connected 2D A* path planner with wind-aware energy edge costs."""

    def __init__(self) -> None:
        self.last_grid_path: List[GridCoord] = []
        self.last_world_path: List[WorldPoint] = []
        self.last_estimated_energy_j: float = 0.0

    def plan(
        self,
        start_pos: WorldPoint,
        goal_pos: WorldPoint,
        obstacles: np.ndarray,
        predicted_winds: Optional[np.ndarray] = None,
        pure_astar: bool = False,
    ) -> List[WorldPoint]:
        """
        Plan a 2D path from start_pos to goal_pos.

        Args:
            start_pos: (x, y) world start coordinate.
            goal_pos: (x, y) world goal coordinate.
            obstacles: (20, 20) boolean array where True marks a no-fly cell.
            predicted_winds: Optional (3, 20, 20, 2) or (20, 20, 2) predicted wind array.
            pure_astar: If True, ignores wind completely and minimizes zero-wind distance/cost.

        Returns:
            List of world (x, y) waypoints from start toward goal_pos.
        """
        start_cell = _find_nearest_free_cell(world_to_cell(*start_pos), obstacles)
        goal_cell = _find_nearest_free_cell(world_to_cell(*goal_pos), obstacles)

        if start_cell is None or goal_cell is None:
            self.last_grid_path = []
            self.last_world_path = [goal_pos]
            self.last_estimated_energy_j = float("inf")
            return self.last_world_path

        if start_cell == goal_cell:
            self.last_grid_path = [start_cell]
            self.last_world_path = [goal_pos]
            dx = goal_pos[0] - start_pos[0]
            dy = goal_pos[1] - start_pos[1]
            wx, wy = self._lookup_wind(start_cell, 0.0, predicted_winds, pure_astar)
            e, _ = estimate_edge_energy(dx, dy, wx, wy)
            self.last_estimated_energy_j = e
            return self.last_world_path

        goal_wx, goal_wy = cell_to_world(*goal_cell)
        # Admissible lower bound on energy per pixel (tailwind-assisted lower bound)
        min_energy_per_px = P_HOVER / (CRUISE_SPEED * 1.35)

        def heuristic(c: int, r: int) -> float:
            wx, wy = cell_to_world(c, r)
            return min_energy_per_px * float(np.hypot(goal_wx - wx, goal_wy - wy))

        open_heap: List[Tuple[float, float, GridCoord]] = []
        heapq.heappush(open_heap, (heuristic(*start_cell), 0.0, start_cell))

        came_from: Dict[GridCoord, GridCoord] = {}
        g_cost: Dict[GridCoord, float] = {start_cell: 0.0}
        g_time: Dict[GridCoord, float] = {start_cell: 0.0}
        closed: set[GridCoord] = set()

        found = False
        while open_heap:
            _, cur_g, current = heapq.heappop(open_heap)
            if current in closed:
                continue
            if current == goal_cell:
                found = True
                break
            closed.add(current)

            cc, cr = current
            cx, cy = cell_to_world(cc, cr)
            cur_t = g_time[current]

            for dc, dr in _NEIGHBORS:
                nc, nr = cc + dc, cr + dr
                if not (0 <= nc < GRID_COLS and 0 <= nr < GRID_ROWS):
                    continue
                if obstacles[nr, nc]:
                    continue
                # Prevent diagonal corner-cutting through adjacent obstacle cells
                if dc != 0 and dr != 0:
                    if obstacles[cr, nc] or obstacles[nr, cc]:
                        continue

                neighbor = (nc, nr)
                if neighbor in closed:
                    continue

                nx, ny = cell_to_world(nc, nr)
                dx = nx - cx
                dy = ny - cy

                if pure_astar:
                    wx, wy = 0.0, 0.0
                else:
                    w1x, w1y = self._lookup_wind(current, cur_t, predicted_winds, pure_astar=False)
                    w2x, w2y = self._lookup_wind(neighbor, cur_t, predicted_winds, pure_astar=False)
                    wx = 0.5 * (w1x + w2x)
                    wy = 0.5 * (w1y + w2y)

                step_energy, step_dt = estimate_edge_energy(dx, dy, wx, wy)
                tentative_g = cur_g + step_energy

                if tentative_g < g_cost.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_cost[neighbor] = tentative_g
                    g_time[neighbor] = cur_t + step_dt
                    f_val = tentative_g + heuristic(nc, nr)
                    heapq.heappush(open_heap, (f_val, tentative_g, neighbor))

        if not found:
            self.last_grid_path = []
            self.last_world_path = [goal_pos]
            self.last_estimated_energy_j = float("inf")
            return self.last_world_path

        # Reconstruct grid path
        grid_path: List[GridCoord] = []
        cur = goal_cell
        while cur in came_from:
            grid_path.append(cur)
            cur = came_from[cur]
        grid_path.append(start_cell)
        grid_path.reverse()

        self.last_grid_path = grid_path

        # Build world waypoints: skip start cell center if there are more cells ahead
        # so the drone heads smoothly forward, and end at exact goal_pos.
        raw_world_path: List[WorldPoint] = [cell_to_world(c, r) for (c, r) in grid_path[1:]]
        if raw_world_path:
            raw_world_path[-1] = goal_pos
        else:
            raw_world_path = [goal_pos]

        smoothed_path = self._smooth_world_path(
            start_pos=start_pos,
            waypoints=raw_world_path,
            obstacles=obstacles,
            predicted_winds=predicted_winds,
            pure_astar=pure_astar,
        )
        est_energy = self.estimate_remaining_energy(
            pos=start_pos,
            waypoints=smoothed_path,
            obstacles=obstacles,
            predicted_winds=predicted_winds,
            pure_astar=pure_astar,
        )
        self.last_estimated_energy_j = est_energy if est_energy is not None else g_cost[goal_cell]
        self.last_world_path = smoothed_path
        return smoothed_path

    @staticmethod
    def _line_of_sight_clear(
        p1: WorldPoint,
        p2: WorldPoint,
        obstacles: np.ndarray,
        clearance_px: float = 11.0,
    ) -> bool:
        """Check whether straight segment p1->p2 is obstacle-free with side clearance."""
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = float(np.hypot(dx, dy))
        if dist < 1e-6:
            c, r = world_to_cell(*p1)
            return not bool(obstacles[r, c])

        nx = -dy / dist * clearance_px
        ny = dx / dist * clearance_px
        steps = max(4, int(np.ceil(dist / 10.0)))
        for i in range(steps + 1):
            t = i / steps
            px = p1[0] + dx * t
            py = p1[1] + dy * t
            for ox, oy in ((0.0, 0.0), (nx, ny), (-nx, -ny)):
                c, r = world_to_cell(px + ox, py + oy)
                if obstacles[r, c]:
                    return False
        return True

    def _segment_energy(
        self,
        p1: WorldPoint,
        p2: WorldPoint,
        arrival_time_s: float,
        predicted_winds: Optional[np.ndarray],
        pure_astar: bool,
    ) -> Tuple[float, float]:
        """Estimate energy and time for a straight segment by sampling wind along it."""
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = float(np.hypot(dx, dy))
        if dist < 1e-6:
            return 0.0, 0.0

        n_sub = max(1, int(np.ceil(dist / 40.0)))
        total_e = 0.0
        total_t = 0.0
        sub_dx = dx / n_sub
        sub_dy = dy / n_sub
        for i in range(n_sub):
            mx = p1[0] + sub_dx * (i + 0.5)
            my = p1[1] + sub_dy * (i + 0.5)
            wx, wy = self._lookup_wind(world_to_cell(mx, my), arrival_time_s + total_t, predicted_winds, pure_astar)
            e, dt = estimate_edge_energy(sub_dx, sub_dy, wx, wy)
            total_e += e
            total_t += dt
        return total_e, total_t

    def _smooth_world_path(
        self,
        start_pos: WorldPoint,
        waypoints: List[WorldPoint],
        obstacles: np.ndarray,
        predicted_winds: Optional[np.ndarray],
        pure_astar: bool,
    ) -> List[WorldPoint]:
        """Prune redundant grid zig-zags while preserving obstacle clearance and wind detours."""
        if len(waypoints) <= 1:
            return waypoints

        full = [start_pos] + list(waypoints)
        # Precompute cumulative energy along raw polyline
        cum_e = [0.0]
        cum_t = [0.0]
        for i in range(len(full) - 1):
            e, dt = self._segment_energy(full[i], full[i + 1], cum_t[-1], predicted_winds, pure_astar)
            cum_e.append(cum_e[-1] + e)
            cum_t.append(cum_t[-1] + dt)

        smoothed: List[WorldPoint] = []
        anchor_idx = 0
        t_cur = 0.0
        n = len(full)

        while anchor_idx < n - 1:
            chosen_idx = anchor_idx + 1
            chosen_dt = cum_t[anchor_idx + 1] - cum_t[anchor_idx]
            # Try farthest valid shortcut first
            for cand_idx in range(n - 1, anchor_idx + 1, -1):
                if not self._line_of_sight_clear(full[anchor_idx], full[cand_idx], obstacles):
                    continue
                direct_e, direct_dt = self._segment_energy(
                    full[anchor_idx],
                    full[cand_idx],
                    t_cur,
                    predicted_winds,
                    pure_astar,
                )
                subpath_e = cum_e[cand_idx] - cum_e[anchor_idx]
                # Only shortcut if it doesn't cut through a higher-energy storm gust
                if direct_e <= subpath_e * 1.005:
                    chosen_idx = cand_idx
                    chosen_dt = direct_dt
                    break

            smoothed.append(full[chosen_idx])
            anchor_idx = chosen_idx
            t_cur += chosen_dt

        return smoothed

    def estimate_remaining_energy(
        self,
        pos: WorldPoint,
        waypoints: List[WorldPoint],
        obstacles: np.ndarray,
        predicted_winds: Optional[np.ndarray],
        pure_astar: bool,
    ) -> Optional[float]:
        """Return estimated remaining energy along waypoints, or None if blocked by an obstacle."""
        if not waypoints:
            return None
        pts = [pos] + list(waypoints)
        total_e = 0.0
        t_cur = 0.0
        for i in range(len(pts) - 1):
            if not self._line_of_sight_clear(pts[i], pts[i + 1], obstacles, clearance_px=6.0):
                return None
            e, dt = self._segment_energy(pts[i], pts[i + 1], t_cur, predicted_winds, pure_astar)
            total_e += e
            t_cur += dt
        return total_e

    @staticmethod
    def _lookup_wind(
        cell: GridCoord,
        arrival_time_s: float,
        predicted_winds: Optional[np.ndarray],
        pure_astar: bool,
    ) -> Tuple[float, float]:
        if pure_astar or predicted_winds is None:
            return 0.0, 0.0

        c, r = cell
        if predicted_winds.ndim == 4:
            # Shape (pred_steps=3, 20, 20, 2)
            step_idx = int(min(predicted_winds.shape[0] - 1, max(0, arrival_time_s / SNAPSHOT_DT)))
            vec = predicted_winds[step_idx, r, c]
            return float(vec[0]), float(vec[1])
        if predicted_winds.ndim == 3:
            vec = predicted_winds[r, c]
            return float(vec[0]), float(vec[1])
        return 0.0, 0.0
