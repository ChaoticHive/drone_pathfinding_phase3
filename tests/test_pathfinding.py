import unittest
from math import inf
from grid3d import Grid3D
from algorithms import bfs, dijkstra, astar


class TestPathfinding(unittest.TestCase):
    def test_empty_3d_grid(self):
        grid = Grid3D(4, 4, 3, set(), {})
        start, goal = (0, 0, 0), (3, 3, 2)
        for algorithm in (bfs, dijkstra, astar):
            result = algorithm(grid, start, goal)
            self.assertEqual(result.path[0], start)
            self.assertEqual(result.path[-1], goal)
            self.assertEqual(len(result.path) - 1, 8)
            self.assertEqual(result.path_cost, 8)

    def test_unreachable(self):
        grid = Grid3D(2, 2, 2, {(1, 0, 0), (0, 1, 0), (0, 0, 1)}, {})
        for algorithm in (bfs, dijkstra, astar):
            result = algorithm(grid, (0, 0, 0), (1, 1, 1))
            self.assertFalse(result.found)
            self.assertEqual(result.path_cost, inf)

    def test_weighted_cost(self):
        # Direct path from (0,0,0) to (2,0,0) has 2 steps, cost 10.
        # Detour via y=1 has 4 steps, cost 4.
        grid = Grid3D(3, 2, 1, set(), {(1, 0, 0): 9.0})
        s, g = (0, 0, 0), (2, 0, 0)
        self.assertEqual(bfs(grid, s, g).path_cost, 10)
        self.assertEqual(dijkstra(grid, s, g).path_cost, 4)
        self.assertEqual(astar(grid, s, g).path_cost, 4)

    def test_start_equals_goal(self):
        grid = Grid3D(1, 1, 1, set(), {})
        for algorithm in (bfs, dijkstra, astar):
            result = algorithm(grid, (0, 0, 0), (0, 0, 0))
            self.assertEqual(result.path, [(0, 0, 0)])
            self.assertEqual(result.path_cost, 0)

    def test_invalid_start(self):
        grid = Grid3D(2, 2, 2, {(0, 0, 0)}, {})
        for algorithm in (bfs, dijkstra, astar):
            with self.assertRaises(ValueError):
                algorithm(grid, (0, 0, 0), (1, 1, 1))

    def test_random_seed_repeatability(self):
        a = Grid3D.random(8, 8, 3, 0.2, 21, weighted=True)
        b = Grid3D.random(8, 8, 3, 0.2, 21, weighted=True)
        self.assertEqual(a.obstacles, b.obstacles)
        self.assertEqual(a.terrain_costs, b.terrain_costs)


if __name__ == '__main__':
    unittest.main()
