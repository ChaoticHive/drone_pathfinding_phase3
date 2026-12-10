"""Property-oriented tests for the visualization and benchmark phase."""
import math
import unittest

from algorithms import bfs, dijkstra, astar, manhattan
from benchmark import run_benchmark
from grid3d import Grid3D


class TestPortfolio(unittest.TestCase):
    def assert_valid_route(self, grid, result, start, goal):
        if not result.found:
            self.assertEqual(result.path_cost, math.inf)
            return
        self.assertEqual(result.path[0], start)
        self.assertEqual(result.path[-1], goal)
        self.assertTrue(all(grid.passable(p) for p in result.path))
        for a, b in zip(result.path, result.path[1:]):
            self.assertEqual(manhattan(a, b), 1)
        self.assertAlmostEqual(result.path_cost, grid.path_cost(result.path))

    def test_consistent_optima_many_random_weighted_grids(self):
        for seed in range(20):
            grid = Grid3D.random(7, 6, 4, .22, seed=seed, weighted=True)
            start, goal = (0,0,0), (6,5,3)
            results = [fn(grid,start,goal) for fn in (bfs,dijkstra,astar)]
            for r in results:
                self.assert_valid_route(grid,r,start,goal)
            self.assertEqual(results[1].found,results[2].found)
            self.assertEqual(results[1].path_cost,results[2].path_cost)
            if results[1].found:
                self.assertGreaterEqual(results[0].path_cost,results[1].path_cost)

    def test_bfs_and_dijkstra_agree_on_unweighted_grids(self):
        for seed in range(10):
            grid = Grid3D.random(7, 6, 4, .2, seed=seed, weighted=False)
            start, goal = (0,0,0), (6,5,3)
            self.assertEqual(bfs(grid,start,goal).path_cost,dijkstra(grid,start,goal).path_cost)

    def test_exploration_recording_matches_expanded_count(self):
        grid = Grid3D.random(6,6,3,.12,seed=2,weighted=True)
        for fn in (bfs,dijkstra,astar):
            traced = fn(grid,(0,0,0),(5,5,2),record_exploration=True)
            normal = fn(grid,(0,0,0),(5,5,2))
            self.assertEqual(len(traced.exploration_order), traced.explored_nodes)
            self.assertEqual(normal.exploration_order, [])
            self.assertEqual(traced.path,normal.path)

    def test_pairing_and_summary_counts(self):
        raw,summary = run_benchmark([4,6], 3, .13, 2, 2, weighted=True)
        self.assertEqual(len(raw), 2*2*3)
        self.assertEqual(len(summary), 2*3)
        self.assertEqual({r['algorithm'] for r in raw},{'BFS','Dijkstra','A*'})
        self.assertTrue(all(s['maps'] == 2 for s in summary))


if __name__ == '__main__':
    unittest.main()
