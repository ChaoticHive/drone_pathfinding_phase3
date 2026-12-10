"""Static, six-connected 3D voxel grid with directional climb/descent costs."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from random import Random
from typing import Iterator

Position = tuple[int, int, int]  # x, y, altitude
DIRECTIONS: tuple[Position, ...] = (
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)
)


@dataclass
class Grid3D:
    width: int
    height: int
    depth: int
    obstacles: set[Position]
    terrain_costs: dict[Position, float]
    ascent_penalty: float = 0.0
    descent_penalty: float = 0.0

    def __post_init__(self) -> None:
        if min(self.width, self.height, self.depth) <= 0:
            raise ValueError('Grid dimensions must be positive')
        if any(not self.in_bounds(p) for p in self.obstacles):
            raise ValueError('Obstacle outside the grid')
        if any(not self.in_bounds(p) or p in self.obstacles for p in self.terrain_costs):
            raise ValueError('Terrain costs must refer to free cells inside the grid')
        if any(not isfinite(c) or c < 1 for c in self.terrain_costs.values()):
            raise ValueError('Terrain costs must be finite and at least 1')
        if any(not isfinite(c) or c < 0 for c in (self.ascent_penalty, self.descent_penalty)):
            raise ValueError('Ascent/descent penalties must be finite and nonnegative')

    def in_bounds(self, p: Position) -> bool:
        x, y, z = p
        return 0 <= x < self.width and 0 <= y < self.height and 0 <= z < self.depth

    def passable(self, p: Position) -> bool:
        return self.in_bounds(p) and p not in self.obstacles

    def neighbors(self, p: Position) -> Iterator[Position]:
        x, y, z = p
        for dx, dy, dz in DIRECTIONS:
            q = (x + dx, y + dy, z + dz)
            if self.passable(q):
                yield q

    def move_cost(self, origin: Position, destination: Position) -> float:
        """Base cost for entering a cell plus directional vertical-movement penalty.

        For a valid six-connected move, dz is -1, 0, or +1. Climbing can
        therefore be more costly than descending; directed edges are allowed.
        These costs are an abstract model, NOT calibrated drone battery energy.
        """
        dz = destination[2] - origin[2]
        return (self.terrain_costs.get(destination, 1.0)
                + (self.ascent_penalty if dz > 0 else 0.0)
                + (self.descent_penalty if dz < 0 else 0.0))

    def path_cost(self, path: list[Position]) -> float:
        return sum(self.move_cost(a, b) for a, b in zip(path, path[1:]))

    @classmethod
    def random(cls, width: int, height: int, depth: int, obstacle_density: float,
               seed: int = 42, start: Position = (0, 0, 0),
               goal: Position | None = None, weighted: bool = False,
               ascent_penalty: float = 0.0, descent_penalty: float = 0.0) -> 'Grid3D':
        """Scatter independent voxel obstacles; retained for baseline comparisons."""
        if not 0 <= obstacle_density <= 1:
            raise ValueError('Obstacle density must be between 0 and 1')
        if min(width, height, depth) <= 0:
            raise ValueError('Grid dimensions must be positive')
        goal = goal if goal is not None else (width - 1, height - 1, depth - 1)
        if not (0 <= start[0] < width and 0 <= start[1] < height and 0 <= start[2] < depth):
            raise ValueError('Start outside the grid')
        if not (0 <= goal[0] < width and 0 <= goal[1] < height and 0 <= goal[2] < depth):
            raise ValueError('Goal outside the grid')
        rng = Random(seed)
        obstacles: set[Position] = set()
        costs: dict[Position, float] = {}
        for z in range(depth):
            for y in range(height):
                for x in range(width):
                    p = (x, y, z)
                    if p not in (start, goal) and rng.random() < obstacle_density:
                        obstacles.add(p)
                    elif weighted and rng.random() < 0.20:
                        costs[p] = float(rng.randint(2, 5))
        return cls(width, height, depth, obstacles, costs,
                   ascent_penalty=ascent_penalty, descent_penalty=descent_penalty)

    @classmethod
    def city(cls, width: int, height: int, depth: int, *,
             building_count: int = 20, seed: int = 42,
             footprint_min: int = 2, footprint_max: int = 4,
             min_building_height: int = 2, max_building_height: int | None = None,
             start: Position = (0, 0, 0), goal: Position | None = None,
             weighted: bool = False, ascent_penalty: float = 0.0,
             descent_penalty: float = 0.0) -> 'Grid3D':
        """Create solid rectangular buildings extending upward from z=0.

        Buildings can overlap, so `building_count` is an *attempt count* and
        does not imply that many distinct structures. Building footprints
        containing the start or goal XY are rejected to protect launch pads.
        No route is forcibly carved; unreachable maps are legitimate outcomes.
        """
        if min(width, height, depth) <= 0:
            raise ValueError('Grid dimensions must be positive')
        if building_count < 0:
            raise ValueError('building_count must be nonnegative')
        if not 1 <= footprint_min <= footprint_max:
            raise ValueError('Invalid building footprint bounds')
        top = depth if max_building_height is None else max_building_height
        if not 1 <= min_building_height <= top <= depth:
            raise ValueError('Building heights must be between 1 and grid depth')
        goal = goal if goal is not None else (width - 1, height - 1, 0)
        if not all(0 <= p[0] < width and 0 <= p[1] < height and 0 <= p[2] < depth
                   for p in (start, goal)):
            raise ValueError('Start or goal outside the grid')

        rng = Random(seed)
        obstacles: set[Position] = set()
        for _ in range(building_count):
            sx = min(width, rng.randint(footprint_min, footprint_max))
            sy = min(height, rng.randint(footprint_min, footprint_max))
            x0 = rng.randint(0, width - sx)
            y0 = rng.randint(0, height - sy)
            # A building must not contain the launch/landing XY footprint.
            if any(x0 <= p[0] < x0 + sx and y0 <= p[1] < y0 + sy
                   for p in (start, goal)):
                continue
            tower_height = rng.randint(min_building_height, top)
            for x in range(x0, x0 + sx):
                for y in range(y0, y0 + sy):
                    for z in range(tower_height):
                        obstacles.add((x, y, z))

        costs: dict[Position, float] = {}
        if weighted:
            for z in range(depth):
                for y in range(height):
                    for x in range(width):
                        p = (x, y, z)
                        if p not in obstacles and rng.random() < 0.15:
                            costs[p] = float(rng.randint(2, 4))

        return cls(width, height, depth, obstacles, costs,
                   ascent_penalty=ascent_penalty, descent_penalty=descent_penalty)
