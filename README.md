# 3D Drone Pathfinding — Data Structures & Algorithms Final Portfolio

A runnable Python project comparing **Breadth-First Search (BFS)**, **Dijkstra's algorithm**, and **A\*** in a **static, fully known, three-dimensional voxel environment**. It includes 3D visualization, route animation, seeded benchmarks, CSV export, and automated tests. **Phase 3 adds building-shaped obstacles, directional climb/descent costs, an altitude-aware A* heuristic, and city-complexity experiments.**

Code was generated with AI assistance

## Quick start

Run these commands **from inside the extracted `drone_pathfinding_phase3/` directory**. Core pathfinding and benchmarking use Python's standard library (Python 3.10+).

```bash
python -m unittest discover -s tests -v
python main.py --size 12 --depth 5 --density 0.15 --weighted --seed 42
```

For 3D visuals, first install optional plotting dependencies:

```bash
python -m pip install -r requirements-visual.txt
```

Create a three-panel route comparison and a GIF of A* following its selected route:

```bash
python main.py --size 12 --depth 5 --density 0.15 --weighted --seed 42 \
  --plot outputs/demo_comparison.png --show-explored

python main.py --size 9 --depth 4 --density 0.15 --weighted --seed 42 \
  --gif outputs/demo_astar.gif --gif-algorithm 'A*'
```

On Windows PowerShell, enter each command **on one line** or use a PowerShell backtick instead of the Unix `\` continuation.

Run paired, repeated performance experiments (CSV files, optionally charts):

```bash
python benchmark.py --sizes 10 14 18 --depth 5 --density 0.20 \
  --seeds 5 --repeats 5 --weighted --charts --out-dir outputs
```

Experiment with different densities by re-running with `--density 0.10`, `0.20`, `0.30`, and different `--out-dir` paths. Use more seeds and timing repetitions for your final report.

## Project files

```text
drone_pathfinding/
├── grid3d.py                # 3D map, obstacles, neighbor generation, terrain costs
├── algorithms.py            # BFS, Dijkstra, A*, optional expansion-order recording
├── main.py                  # Single scenario: metrics, comparison PNG, route GIF
├── visualize.py             # Draw translucent 3D obstacle voxels and routes
├── benchmark.py             # Phase 2 paired seeded benchmarks, summary CSV, charts
├── city_experiments.py      # Phase 3 city benchmarks, demo images, CSV export
├── requirements-visual.txt  # Matplotlib and Pillow (optional)
├── tests/
│   ├── test_pathfinding.py  # Base algorithm behavior and boundary cases
│   ├── test_portfolio.py    # Path validity, paired results, trace, benchmark checks
│   └── test_phase3.py       # City solids, climb costs, heuristic proof checks
└── outputs/
    ├── demo_comparison.png
    ├── demo_astar.gif
    ├── benchmark_raw.csv
    ├── benchmark_summary.csv
    ├── benchmark_runtime.png
    ├── benchmark_expanded.png
    ├── benchmark_cost_ratio.png
    ├── city_route_comparison.png
    ├── altitude_cost_tradeoff.png
    ├── city_runtime.png, city_expanded.png, city_cost_ratio.png
    └── city_raw.csv, city_summary.csv
```

## Map model

- The coordinate `(x, y, z)` identifies a unit-sized voxel. `z` represents altitude.
- Each free voxel has up to **six** neighbors: `±x`, `±y`, `±z`. No diagonal movement.
- `obstacles: set[Position]` stores blocked voxels; membership tests are *expected* O(1).
- Other, unblocked cells are implicit; each `grid.neighbors(u)` call yields passable neighbors as needed instead of storing all graph edges.
- Travel cost of `u -> v` is the cost of **entering destination cell `v`**, default 1.0. Weighted maps assign some unblocked cells costs above 1.
- For upward moves, add `ascent_penalty`; for downward moves, add `descent_penalty`. These are configurable nonnegative *abstract* costs, not measured power consumption.
- `Grid3D.city(...)` places solid rectangular building footprints from ground level `z=0` up to randomized heights; they may overlap, so a building count is an *attempt count*. These structures can be flown around or over.
- The start and goal are protected from randomized obstacles. **The generator does not guarantee a route**; all algorithms report no path if disconnected.
- This is algorithmic navigation, **not** realistic drone control: it ignores acceleration, battery, wind, turning radius, sensors, and dynamic obstacles.

## Algorithms and data structures

| Technique | Structure | Expected operation cost / purpose |
|---|---|---|
| BFS | `collections.deque` | O(1) FIFO enqueue/dequeue; fewest steps |
| Dijkstra and A* | `heapq` binary min-heap | O(log V) selection for minimum priority on bounded-degree grid |
| All searches | `dict` / `set` | Expected O(1) parent, best-cost, and membership lookup |
| Environment | Dimensions + blocked-cell set | O(1) generation of up to six candidate neighbors |
| Reconstruct solution | Parent pointers | O(L) for L path length |

With V reachable/free voxels and E directed neighbor connections (`E ≤ 6V`):

- **BFS:** O(V + E) time and O(V) auxiliary space; optimal by number of moves on an unweighted grid.
- **Dijkstra:** O((V + E) log V) time and O(V + E) auxiliary space with lazy duplicate heap entries; optimal nonnegative travel cost.
- **A\*:** Same O((V + E) log V) bound for this implementation with a consistent heuristic and bounded-degree graph; optimal cost, but heuristic-guided.

Because E = O(V) on this grid, we can simplify BFS to **O(V)** and Dijkstra / A* to **O(V log V)** in the worst case. Dictionary and set complexities are expected, not strict worst-case guarantees.

### A* heuristic

For `a = ascent_penalty`, `d = descent_penalty` and goal `g`:

```text
up   = max(0, goal_z - z)
down = max(0, z - goal_z)
h(n) = abs(x - goal_x) + abs(y - goal_y) + (1+a)*up + (1+d)*down
```

This is the obstacle-free lower bound on the cost of the mandatory axis-aligned movements. It is **admissible and consistent** because every edge has a base cost of at least 1 and incurs the matching vertical penalty. Ordinary 3D Manhattan distance is recovered when `a=d=0`. A* remains optimal with the `settled` set even when climb and descent costs are asymmetric. If diagonal moves or cheaper-than-1 costs are introduced, reevaluate this heuristic.

### Search bookkeeping

`SearchResult` reports `path`, `path_cost`, `explored_nodes`, and `max_frontier`. The optional `record_exploration=True` stores the order of expanded nodes, used only when a visualization requests it. `heapq` has no decrease-key operation; Dijkstra and A* allow duplicate heap entries and discard obsolete entries when popped.

## What the plots mean

- **`demo_comparison.png`:** three views of **the same 3D map**; translucent grey cubes are obstacles, green is the starting voxel, red is the goal, and each colored line is the algorithm's route. Optional faint green dots mark expanded cells.
- **`demo_astar.gif`:** the drone follows the previously computed A* path. This depicts route **execution**, not the A* search process.
- **`benchmark_runtime.png`:** median elapsed time vs. environment size. This excludes Matplotlib and `tracemalloc` overhead.
- **`benchmark_expanded.png`:** mean number of nodes expanded vs. environment size.
- **`benchmark_cost_ratio.png`:** mean `path_cost / Dijkstra_optimal_cost`. A ratio of 1 means the route has minimum travel cost for the evaluated map.
- **`city_runtime.png`, `city_expanded.png`, `city_cost_ratio.png`:** aggregate city-experiment charts, not visualizations of an individual route.
- **`city_route_comparison.png` and `altitude_cost_tradeoff.png`:** fixed demonstration images produced by `city_experiments.py --demos` (or `--demo-only`); they do not use the maps from the current experiment batch.
- **GIFs:** `main.py --gif` animates one selected algorithm following its computed route. `--gif-algorithm` accepts `BFS`, `Dijkstra`, or `A*`; A* is the default.

Chart, demo, and CSV outputs use fixed filenames in the output directory and are overwritten when those same outputs are generated again.

## Timing and interpretation cautions

- Every algorithm runs on **identical maps** for each seed and size. Each map is executed repeatedly; we store its median duration, then summarize with a median across seeds.
- Timed runs exclude plotting, CSV export and memory tracing. A one-time untimed warmup occurs per algorithm and map.
- Time measurements remain sensitive to CPU, temperature, OS scheduling, interpreter version, and background processes.
- Some random maps may be unreachable. Summary tables report how many generated maps were solved. Unreachable maps contribute expansion/time measurements but **not** path cost ratios.
- A* does **not** always win; its heuristic may be insufficiently informative or add overhead.
- `main.py` prints one-off `tracemalloc` peak allocation samples; these are **not** process RSS or a substitute for properly controlled memory benchmarks.

## Phase 3: reproduce the building and altitude experiments

Run a single city map with 24 attempted buildings, weighting, and more expensive ascents:

```bash
python main.py --environment city --size 16 --depth 7 --buildings 24 --seed 7 --weighted --ascent-penalty 3 --descent-penalty 0.5 --plot outputs/my_city.png
```

Run **paired benchmarks** across sparse, medium, and dense city scenarios:

```bash
python city_experiments.py --size 18 --depth 7 --buildings 6 18 35 --seeds 10 --repeats 3 --weighted --ascent-penalty 3 --descent-penalty 0.5 --charts --demos
```

`--charts` writes the three aggregate city charts. `--demos` writes the two fixed demonstration images; neither option creates a GIF. To visualize the actual routes for one map, use `main.py` with the same map settings. For example, `--seeds 10` runs seeds 0 through 9, so this plots the 18-building map for seed 0:

```bash
python main.py --environment city --size 18 --depth 7 --buildings 18 --seed 0 --weighted --ascent-penalty 3 --descent-penalty 0.5 --plot outputs/city_actual_routes.png --show-explored
```

To animate one algorithm on that map, specify a GIF path and optionally select the algorithm (A* by default). Run the command separately for each algorithm you want to compare, using a different output filename:

```bash
python main.py --environment city --size 18 --depth 7 --buildings 18 --seed 0 --weighted --ascent-penalty 3 --descent-penalty 0.5 --gif outputs/city_dijkstra.gif --gif-algorithm Dijkstra
```

Generate only the two fixed demo images with:

```bash
python city_experiments.py --demo-only
```

Each seeded map is identical across the algorithms; visualizations are excluded from the timed loop. CSV files contain raw per-map results and grouped summaries, with solved-map counts explicitly reported. Increasing building density may *decrease* runtime for some algorithms because it reduces reachable volume, so do not claim runtime must increase with blockage. Tests include a small reproducible case where 8 moves over a building cost more than 10 moves around it once climbing is penalized.

## Portfolio deliverable
Commands run for portfolio analysis:
```bash
python city_experiments.py --size 102 --depth 96 --buildings 83 112 161 --seeds 10 --repeats 3 --weighted --ascent-penalty 3 --descent-penalty 1 --charts --out-dir cityPortfolio
python main.py --environment city --size 102 --depth 96 --buildings 83 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_83_BFS.gif --gif-algorithm BFS
python main.py --environment city --size 102 --depth 96 --buildings 83 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_83_Dijkstra.gif --gif-algorithm Dijkstra
python main.py --environment city --size 102 --depth 96 --buildings 83 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_83_Astar.gif --gif-algorithm "A*"
python main.py --environment city --size 102 --depth 96 --buildings 112 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_112_BFS.gif --gif-algorithm BFS
python main.py --environment city --size 102 --depth 96 --buildings 112 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_112_Dijkstra.gif --gif-algorithm Dijkstra
python main.py --environment city --size 102 --depth 96 --buildings 112 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_112_Astar.gif --gif-algorithm "A*"
python main.py --environment city --size 102 --depth 96 --buildings 161 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_161_BFS.gif --gif-algorithm BFS
python main.py --environment city --size 102 --depth 96 --buildings 161 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_161_Dijkstra.gif --gif-algorithm Dijkstra
python main.py --environment city --size 102 --depth 96 --buildings 161 --seed 12371298 --weighted --ascent-penalty 3 --descent-penalty 1 --gif cityPortfolio\city_161_Astar.gif --gif-algorithm "A*"
```