"""BFS, Dijkstra and A* on a static, six-connected 3D grid.

BFS minimizes the number of moves. Dijkstra and A* minimize total movement cost.
Pass record_exploration=True only for visualization, not timed benchmarks.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from math import inf

from grid3d import Grid3D, Position


@dataclass
class SearchResult:
    algorithm: str
    path: list[Position]
    path_cost: float
    explored_nodes: int
    max_frontier: int
    exploration_order: list[Position] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.path)


def _validate(grid: Grid3D, start: Position, goal: Position) -> None:
    if not grid.passable(start) or not grid.passable(goal):
        raise ValueError('Start and goal must be inside the grid and obstacle-free')


def _reconstruct(parents: dict[Position, Position | None], goal: Position) -> list[Position]:
    if goal not in parents:
        return []
    path: list[Position] = []
    current: Position | None = goal
    while current is not None:
        path.append(current)
        current = parents[current]
    path.reverse()
    return path


def bfs(grid: Grid3D, start: Position, goal: Position,
        *, record_exploration: bool = False) -> SearchResult:
    """Queue-based BFS: O(V+E) time, O(V) extra space."""
    _validate(grid, start, goal)
    frontier = deque([start])
    parents: dict[Position, Position | None] = {start: None}
    visited = []
    explored = 0
    peak = 1

    while frontier:
        u = frontier.popleft()
        explored += 1
        if record_exploration:
            visited.append(u)
        if u == goal:
            path = _reconstruct(parents, goal)
            return SearchResult('BFS', path, grid.path_cost(path), explored, peak, visited)
        for v in grid.neighbors(u):
            if v not in parents:
                parents[v] = u  # marked discovered upon enqueue
                frontier.append(v)
        peak = max(peak, len(frontier))
    return SearchResult('BFS', [], inf, explored, peak, visited)


def manhattan(a: Position, b: Position) -> int:
    """3D Manhattan distance. Admissible since each axis move costs at least one."""
    return sum(abs(x - y) for x, y in zip(a, b))


def altitude_aware_heuristic(grid: Grid3D, current: Position, goal: Position) -> float:
    """Consistent obstacle-free lower bound on travel cost for 6-connected motion.

    Horizontal changes cost at least 1. Ascending changes cost at least
    1 + ascent_penalty, and descending changes cost at least
    1 + descent_penalty. Every feasible route requires the corresponding
    number of net horizontal and vertical moves.
    """
    dx = abs(current[0] - goal[0])
    dy = abs(current[1] - goal[1])
    up = max(0, goal[2] - current[2])
    down = max(0, current[2] - goal[2])
    return dx + dy + (1 + grid.ascent_penalty) * up + (1 + grid.descent_penalty) * down


def _best_first(grid: Grid3D, start: Position, goal: Position,
                use_heuristic: bool, record_exploration: bool) -> SearchResult:
    _validate(grid, start, goal)
    name = 'A*' if use_heuristic else 'Dijkstra'
    order = count()
    # (f = g + h, insertion counter, g-at-insertion, position)
    # Counter stabilizes ties. Duplicate entries avoid the need for heap decrease-key.
    frontier: list[tuple[float, int, float, Position]] = []
    heappush(frontier, (altitude_aware_heuristic(grid, start, goal) if use_heuristic else 0.0,
                        next(order), 0.0, start))
    costs: dict[Position, float] = {start: 0.0}
    parents: dict[Position, Position | None] = {start: None}
    settled: set[Position] = set()
    visited = []
    explored = 0
    peak = 1

    while frontier:
        _f, _tie, g_at_push, u = heappop(frontier)
        if u in settled or g_at_push != costs[u]:
            continue  # stale heap entry
        settled.add(u)
        explored += 1
        if record_exploration:
            visited.append(u)
        if u == goal:
            return SearchResult(name, _reconstruct(parents, goal), costs[u],
                                explored, peak, visited)
        for v in grid.neighbors(u):
            if v in settled:
                continue  # safe for Dijkstra and A* with consistent heuristic
            new_g = costs[u] + grid.move_cost(u, v)
            if new_g < costs.get(v, inf):
                costs[v] = new_g
                parents[v] = u
                h = altitude_aware_heuristic(grid, v, goal) if use_heuristic else 0
                heappush(frontier, (new_g + h, next(order), new_g, v))
        peak = max(peak, len(frontier))
    return SearchResult(name, [], inf, explored, peak, visited)


def dijkstra(grid: Grid3D, start: Position, goal: Position,
             *, record_exploration: bool = False) -> SearchResult:
    """Optimal total cost; O((V+E) log V) for our bounded-degree grid."""
    return _best_first(grid, start, goal, False, record_exploration)


def astar(grid: Grid3D, start: Position, goal: Position,
          *, record_exploration: bool = False) -> SearchResult:
    """Optimal cost using a consistent altitude-aware 3D Manhattan heuristic."""
    return _best_first(grid, start, goal, True, record_exploration)
