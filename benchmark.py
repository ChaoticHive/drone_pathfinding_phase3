"""Repeatable, paired comparisons of BFS / Dijkstra / A*.

Every algorithm gets exactly the same seeded map. Timer excludes plotting,
file I/O and tracemalloc; per-map timing is median of repeated runs.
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


def run_benchmark(sizes: list[int], depth: int, density: float,
                  seeds: int, repeats: int, weighted: bool) -> tuple[list[dict], list[dict]]:
    if seeds < 1 or repeats < 1 or depth < 1 or any(s < 1 for s in sizes):
        raise ValueError('sizes, depth, seeds and repeats must be positive')
    rows: list[dict] = []
    for size in sizes:
        for seed in range(seeds):
            grid = Grid3D.random(size, size, depth, density, seed=seed, weighted=weighted)
            start = (0,0,0)
            goal = (size-1,size-1,depth-1)
            # One untimed warmup per algorithm; repeated calls return same path results.
            results = {}
            for algorithm in ALGORITHMS:
                algorithm(grid,start,goal)
                samples = []
                for _ in range(repeats):
                    t0 = perf_counter_ns()
                    result = algorithm(grid,start,goal)
                    samples.append((perf_counter_ns()-t0)/1_000_000)
                results[result.algorithm] = (result, median(samples))
            if not isclose(results['Dijkstra'][0].path_cost,
                           results['A*'][0].path_cost, rel_tol=1e-10, abs_tol=1e-10):
                raise AssertionError(f'Dijkstra and A* disagree on {size=} {seed=}')
            optimal = results['Dijkstra'][0].path_cost
            for name, (r, time_ms) in results.items():
                rows.append({
                    'size': size, 'depth': depth, 'cells': size*size*depth,
                    'obstacle_density': density, 'seed': seed, 'weighted': weighted,
                    'algorithm': name, 'found': int(r.found),
                    'moves': len(r.path)-1 if r.found else '',
                    'cost': r.path_cost if r.found else '',
                    'cost_ratio': round(r.path_cost/optimal,6) if r.found and optimal not in (0, inf) else '',
                    'expanded': r.explored_nodes,
                    'max_frontier': r.max_frontier, 'median_ms': time_ms
                })
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['size'], row['algorithm'])].append(row)
    summaries = []
    for (size,name), group in sorted(grouped.items()):
        solved = [r for r in group if r['found']]
        ratios = [float(r['cost_ratio']) for r in solved if r['cost_ratio'] != '']
        summaries.append({
            'size': size, 'depth': depth, 'cells': size*size*depth,
            'algorithm': name, 'maps': len(group), 'solved': len(solved),
            'median_ms': median(r['median_ms'] for r in group),
            'mean_expanded': round(mean(r['expanded'] for r in group),2),
            'mean_max_frontier': round(mean(r['max_frontier'] for r in group),2),
            'mean_cost_ratio': round(mean(ratios),4) if ratios else ''
        })
    return rows, summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as output:
        writer = csv.DictWriter(output,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_charts(summary: list[dict], directory: Path) -> list[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit('Charts require Matplotlib: pip install -r requirements-visual.txt') from exc
    from visualize import COLORS
    sizes = sorted({r['size'] for r in summary})
    specs = [
        ('median_ms', 'Median runtime over maps and repeats', 'Milliseconds', 'benchmark_runtime.png'),
        ('mean_expanded', 'Mean expanded nodes', 'Expanded nodes', 'benchmark_expanded.png'),
        ('mean_cost_ratio', 'Mean route cost relative to Dijkstra optimum', 'Cost / optimal cost', 'benchmark_cost_ratio.png'),
    ]
    created = []
    for field,title,ylabel,filename in specs:
        fig,ax = plt.subplots(figsize=(8,4.5), layout='constrained')
        for algorithm in ('BFS','Dijkstra','A*'):
            series = [next(r for r in summary if r['size']==size and r['algorithm']==algorithm) for size in sizes]
            xs = [r['cells'] for r in series if r[field] != '']
            ys = [float(r[field]) for r in series if r[field] != '']
            if xs:
                ax.plot(xs,ys,marker='o',linewidth=2,label=algorithm,color=COLORS[algorithm])
        ax.set(title=title, xlabel='Total grid cells (width × height × depth)', ylabel=ylabel)
        ax.grid(True,alpha=.23)
        ax.legend(loc='best')
        if field=='mean_cost_ratio':
            ax.axhline(1.0, color='#555555', linestyle='--', linewidth=.9, alpha=.7)
        destination = directory / filename
        fig.savefig(destination,dpi=160,facecolor='white')
        plt.close(fig)
        created.append(destination)
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description='Paired, seeded pathfinding benchmarks')
    parser.add_argument('--sizes', type=int,nargs='+',default=[10,14,18],help='Width and height values')
    parser.add_argument('--depth', type=int,default=5)
    parser.add_argument('--density', type=float,default=.2)
    parser.add_argument('--seeds',type=int,default=5,help='Number of independent map seeds')
    parser.add_argument('--repeats',type=int,default=5,help='Timed runs per map/algorithm')
    parser.add_argument('--weighted', action='store_true')
    parser.add_argument('--out-dir',type=Path,default=Path('outputs'))
    parser.add_argument('--charts',action='store_true',help='Save PNG charts (requires Matplotlib)')
    args = parser.parse_args()
    rows,summary = run_benchmark(args.sizes,args.depth,args.density,args.seeds,args.repeats,args.weighted)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    write_csv(args.out_dir/'benchmark_raw.csv',rows)
    write_csv(args.out_dir/'benchmark_summary.csv',summary)
    print(f'{"Size":<7} {"Algorithm":<11} {"Solved":>7} {"Median ms":>11} {"Mean nodes":>12} {"Mean cost/opt":>14}')
    for s in summary:
        cost = f'{s["mean_cost_ratio"]:.3f}' if s['mean_cost_ratio'] != '' else 'N/A'
        print(f'{s["size"]:<7} {s["algorithm"]:<11} {s["solved"]:>3}/{s["maps"]:<3} '
              f'{s["median_ms"]:>11.4f} {s["mean_expanded"]:>12.1f} {cost:>14}')
    print(f'Raw & summary CSV: {args.out_dir.resolve()}')
    if args.charts:
        print('Charts:',', '.join(str(p) for p in save_charts(summary,args.out_dir)))
    print('Interpretation: times are paired by map and medians of repeated runs; '
          'results vary with CPU and background load.')


if __name__ == '__main__':
    main()
