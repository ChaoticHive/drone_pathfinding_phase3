"""Phase 3 tests: structural buildings, directed costs and heuristic validity."""
import math
import unittest
from algorithms import bfs, dijkstra, astar, altitude_aware_heuristic, manhattan
from city_experiments import run_city_experiments
from grid3d import Grid3D


class TestCityAndAltitude(unittest.TestCase):
    def test_buildings_are_grounded_solid_columns_and_reproducible(self):
        inputs = dict(width=12, height=11, depth=6, building_count=27, seed=11,
                      start=(0, 0, 1), goal=(11, 10, 1))
        a = Grid3D.city(**inputs)
        b = Grid3D.city(**inputs)
        self.assertEqual(a.obstacles, b.obstacles)
        for x, y, z in a.obstacles:
            self.assertTrue(all((x, y, low) in a.obstacles for low in range(z)))
        for p in (inputs['start'], inputs['goal']):
            self.assertTrue(all((p[0], p[1], z) not in a.obstacles for z in range(a.depth)))

    def test_costs_are_directional(self):
        grid = Grid3D(2, 2, 3, set(), {}, ascent_penalty=4, descent_penalty=.5)
        self.assertEqual(grid.move_cost((0, 0, 0), (0, 0, 1)), 5.0)
        self.assertEqual(grid.move_cost((0, 0, 1), (0, 0, 0)), 1.5)
        self.assertEqual(grid.move_cost((0, 0, 0), (1, 0, 0)), 1.0)

    def test_negative_climb_penalty_is_rejected(self):
        with self.assertRaises(ValueError):
            Grid3D(2, 2, 2, set(), {}, ascent_penalty=-2)
        with self.assertRaises(ValueError):
            Grid3D(2, 2, 2, set(), {}, descent_penalty=math.inf)

    def test_barrier_shortest_steps_and_lowest_cost_diverge(self):
        barriers = {(x, y, z) for x in range(2, 5) for y in range(1, 4)
                    for z in (0, 1)}
        start, goal = (0, 2, 1), (6, 2, 1)
        flat = Grid3D(7, 5, 4, barriers, {})
        costly = Grid3D(7, 5, 4, barriers, {}, ascent_penalty=3)
        self.assertEqual(astar(flat, start, goal).path_cost, 8)
        r_bfs = bfs(costly, start, goal)
        r_dij = dijkstra(costly, start, goal)
        r_a = astar(costly, start, goal)
        self.assertEqual(len(r_bfs.path) - 1, 8)
        self.assertEqual(r_bfs.path_cost, 11)
        self.assertEqual(len(r_a.path) - 1, 10)
        self.assertEqual(r_dij.path_cost, 10)
        self.assertEqual(r_a.path_cost, 10)
        self.assertEqual(max(z for x, y, z in r_a.path), 1)

    def test_heuristic_is_consistent_on_directed_weighted_edges(self):
        grid = Grid3D.random(5, 4, 4, .15, seed=17, weighted=True,
                             ascent_penalty=2.5, descent_penalty=.75)
        goal = (4, 3, 3)
        for z in range(grid.depth):
            for y in range(grid.height):
                for x in range(grid.width):
                    u = (x, y, z)
                    if not grid.passable(u):
                        continue
                    h_u = altitude_aware_heuristic(grid, u, goal)
                    self.assertGreaterEqual(h_u, 0)
                    for v in grid.neighbors(u):
                        self.assertLessEqual(h_u, grid.move_cost(u, v) +
                                             altitude_aware_heuristic(grid, v, goal) + 1e-9)

    def test_heuristic_admissible_for_asymmetric_costs(self):
        g = Grid3D.city(5, 5, 4, building_count=5, seed=21,
                        start=(0, 0, 1), goal=(4, 4, 1),
                        ascent_penalty=4, descent_penalty=.5, weighted=True)
        goal = (4, 4, 1)
        for z in range(4):
            for y in range(5):
                for x in range(5):
                    pos = (x, y, z)
                    if g.passable(pos):
                        exact = dijkstra(g, pos, goal).path_cost
                        self.assertLessEqual(altitude_aware_heuristic(g, pos, goal),
                                             exact + 1e-9)

    def test_dijkstra_astar_optimality_multiple_cities_and_penalties(self):
        for seed in range(16):
            for penalty in (0.0, 1.5, 4.0):
                grid = Grid3D.city(10, 10, 5, building_count=14, seed=seed,
                                   start=(0, 0, 1), goal=(9, 9, 1),
                                   weighted=True, ascent_penalty=penalty,
                                   descent_penalty=.5)
                dj = dijkstra(grid, (0, 0, 1), (9, 9, 1))
                a = astar(grid, (0, 0, 1), (9, 9, 1))
                self.assertEqual(dj.found, a.found)
                self.assertAlmostEqual(dj.path_cost, a.path_cost)
                if a.found:
                    self.assertAlmostEqual(a.path_cost, grid.path_cost(a.path))
                    self.assertTrue(all(grid.passable(p) for p in a.path))
                    self.assertTrue(all(manhattan(u, v) == 1
                                        for u, v in zip(a.path, a.path[1:])))

    def test_city_experiment_pairing_and_csv_compatible_summary(self):
        raw, summary = run_city_experiments(size=5, depth=3,
                                            building_counts=(0, 3), seeds=2,
                                            repeats=1)
        self.assertEqual(len(raw), 2 * 2 * 3)
        self.assertEqual(len(summary), 2 * 3)
        self.assertTrue(all(row['maps'] == 2 for row in summary))
        self.assertTrue(all(row['solved'] <= 2 for row in summary))


if __name__ == '__main__':
    unittest.main()
