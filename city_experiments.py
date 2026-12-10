"""Phase 3 experiments: building complexity and altitude-aware 3D path costs.

Examples:
    python city_experiments.py --buildings 6 18 35 --seeds 10 --repeats 3 --charts
    python city_experiments.py --demo-only
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from math import inf, isclose
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from algorithms import astar, bfs, dijkstra
from grid3d import Grid3D

ALGORITHMS = (bfs, dijkstra, astar)


def run_city_experiments(*, size: int = 18, depth: int = 7,
                         building_counts: tuple[int, ...] = (6, 18, 35),
                         seeds: int = 10, repeats: int = 3,
                         ascent_penalty: float = 3.0,
                         descent_penalty: float = 0.5,
                         weighted: bool = True) -> tuple[list[dict], list[dict]]:
    if size < 2 or depth < 2 or seeds < 1 or repeats < 1 or not building_counts:
        raise ValueError('size/depth >= 2, nonempty counts, seeds/repeats >= 1 required')
    if any(b < 0 for b in building_counts):
        raise ValueError('Building counts must be nonnegative')
    rows: list[dict] = []
    for n_buildings in building_counts:
        for seed in range(seeds):
            start = (0, 0, 1)
            goal = (size - 1, size - 1, 1)
            grid = Grid3D.city(size, size, depth,
                               building_count=n_buildings,
                               seed=seed, start=start, goal=goal,
                               weighted=weighted,
                               ascent_penalty=ascent_penalty,
                               descent_penalty=descent_penalty)
            results: dict[str, tuple] = {}
            for method in ALGORITHMS:
                method(grid, start, goal)  # untimed warmup
                timings = []
                for _ in range(repeats):
                    beginning = perf_counter_ns()
                    result = method(grid, start, goal)
                    timings.append((perf_counter_ns() - beginning) / 1_000_000)
                results[result.algorithm] = (result, median(timings))
            optimum = results['Dijkstra'][0].path_cost
            if not isclose(optimum, results['A*'][0].path_cost,
                           rel_tol=1e-10, abs_tol=1e-10):
                raise AssertionError(f'A* and Dijkstra disagree at {n_buildings=}, {seed=}')
            if results['BFS'][0].found != results['Dijkstra'][0].found:
                raise AssertionError(f'Algorithms disagree on reachability {seed=}')
            for name, (r, elapsed) in results.items():
                rows.append({
                    'building_attempts': n_buildings,
                    'seed': seed, 'size': size, 'depth': depth,
                    'blocked_voxels': len(grid.obstacles),
                    'blocked_fraction': round(len(grid.obstacles) / (size * size * depth), 4),
                    'ascent_penalty': ascent_penalty, 'descent_penalty': descent_penalty,
                    'weighted': int(weighted), 'algorithm': name,
                    'found': int(r.found),
                    'steps': len(r.path) - 1 if r.found else '',
                    'cost': r.path_cost if r.found else '',
                    'cost_ratio': round(r.path_cost / optimum, 6) if r.found and optimum not in (inf, 0) else '',
                    'explored': r.explored_nodes,
                    'peak_frontier_entries': r.max_frontier,
                    'median_ms': round(elapsed, 6)
                })
    groups = defaultdict(list)
    for row in rows:
        groups[(row['building_attempts'], row['algorithm'])].append(row)
    summary = []
    for (n_buildings, name), samples in sorted(groups.items()):
        solved = [x for x in samples if x['found']]
        ratios = [float(x['cost_ratio']) for x in solved if x['cost_ratio'] != '']
        summary.append({
            'building_attempts': n_buildings, 'algorithm': name,
            'maps': len(samples), 'solved': len(solved),
            'mean_blocked_fraction': round(mean(s['blocked_fraction'] for s in samples), 4),
            'median_ms': round(median(s['median_ms'] for s in samples), 4),
            'mean_explored': round(mean(s['explored'] for s in samples), 2),
            'mean_peak_frontier': round(mean(s['peak_frontier_entries'] for s in samples), 2),
            'mean_cost_ratio': round(mean(ratios), 4) if ratios else ''
        })
    return rows, summary


def save_csv(destination: Path, rows: list[dict]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def save_city_charts(summary: list[dict], out_dir: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit('Install Matplotlib from requirements-visual.txt') from exc
    from visualize import COLORS
    out_dir.mkdir(parents=True, exist_ok=True)
    created = []
    series_defs = [
        ('median_ms', 'Median runtime across repeated seeded city maps',
         'Median runtime (ms)', 'city_runtime.png'),
        ('mean_explored', 'Mean expanded nodes by building complexity',
         'Expanded nodes', 'city_expanded.png'),
        ('mean_cost_ratio', 'Mean route cost relative to Dijkstra optimum',
         'Path cost / minimum path cost', 'city_cost_ratio.png')
    ]
    for key, title, y_label, filename in series_defs:
        fig, ax = plt.subplots(figsize=(8.2, 4.8), layout='constrained')
        for name in ('BFS', 'Dijkstra', 'A*'):
            items = sorted([s for s in summary if s['algorithm'] == name],
                           key=lambda r: r['building_attempts'])
            items = [s for s in items if s[key] != '']
            ax.plot([s['building_attempts'] for s in items],
                    [float(s[key]) for s in items], '-o', linewidth=2,
                    color=COLORS[name], label=name)
        if key == 'mean_cost_ratio':
            ax.axhline(1, color='#777777', linestyle='--', linewidth=1)
        ax.set(title=title, xlabel='Attempted building placements', ylabel=y_label)
        ax.legend()
        ax.grid(alpha=.2)
        p = out_dir / filename
        fig.savefig(p, dpi=160, facecolor='white')
        plt.close(fig)
        created.append(p)
    return created


def save_phase3_demos(out_dir: Path) -> tuple[Path, Path]:
    from visualize import save_altitude_tradeoff, save_comparison
    out_dir.mkdir(parents=True, exist_ok=True)
    size, depth = 16, 7
    s, g = (0, 0, 1), (size - 1, size - 1, 1)
    city = Grid3D.city(size, size, depth, seed=7, building_count=30,
                       start=s, goal=g, weighted=True,
                       ascent_penalty=3.0, descent_penalty=0.5)
    results = [fn(city, s, g) for fn in ALGORITHMS]
    comparison_path = save_comparison(city, s, g, results,
                                      out_dir / 'city_route_comparison.png')

    # A fixed barrier geometry where the cheapest path flips once climbing
    # incurs a penalty: crossing over is 8 moves, going around is 10 moves.
    barrier = {(x, y, z) for x in range(2, 5) for y in range(1, 4)
               for z in range(2)}
    flat = Grid3D(7, 5, 4, barrier, {})
    climb = Grid3D(7, 5, 4, barrier, {}, ascent_penalty=3.0)
    altitude_path = save_altitude_tradeoff(flat, climb,
                                           (0, 2, 1), (6, 2, 1),
                                           out_dir / 'altitude_cost_tradeoff.png')
    return comparison_path, altitude_path


def main() -> None:
    parser = argparse.ArgumentParser(description='Phase 3 city and altitude-cost experiments')
    parser.add_argument('--size', type=int, default=18)
    parser.add_argument('--depth', type=int, default=7)
    parser.add_argument('--buildings', type=int, nargs='+', default=[6, 18, 35])
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--ascent-penalty', type=float, default=3.0)
    parser.add_argument('--descent-penalty', type=float, default=0.5)
    parser.add_argument('--weighted', action='store_true')
    parser.add_argument('--charts', action='store_true')
    parser.add_argument('--demos', action='store_true')
    parser.add_argument('--demo-only', action='store_true')
    parser.add_argument('--out-dir', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    if args.demo_only:
        for item in save_phase3_demos(args.out_dir):
            print(f'Saved demo: {item.resolve()}')
        return
    raw, summary = run_city_experiments(size=args.size, depth=args.depth,
                                        building_counts=tuple(args.buildings),
                                        seeds=args.seeds, repeats=args.repeats,
                                        ascent_penalty=args.ascent_penalty,
                                        descent_penalty=args.descent_penalty,
                                        weighted=args.weighted)
    save_csv(args.out_dir / 'city_raw.csv', raw)
    save_csv(args.out_dir / 'city_summary.csv', summary)
    print(f'{"Buildings":<10} {"Algorithm":<11} {"Solved":<9} '
          f'{"Blocked":>8} {"Median ms":>10} {"Explored":>10} {"Cost ratio":>11}')
    for r in summary:
        print(f'{r["building_attempts"]:<10} {r["algorithm"]:<11} '
              f'{str(r["solved"])+"/"+str(r["maps"]):<9} '
              f'{100*r["mean_blocked_fraction"]:>7.1f}% '
              f'{r["median_ms"]:>10.4f} {r["mean_explored"]:>10.1f} '
              f'{str(r["mean_cost_ratio"]):>11}')
    if args.charts:
        for item in save_city_charts(summary, args.out_dir):
            print(f'Saved chart: {item.resolve()}')
    if args.demos:
        for item in save_phase3_demos(args.out_dir):
            print(f'Saved demo: {item.resolve()}')


if __name__ == '__main__':
    main()
