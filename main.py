"""Run and optionally visualize a single 3D drone pathfinding scenario."""
import argparse
from time import perf_counter
from tracemalloc import start as trace_start, get_traced_memory, stop as trace_stop
from pathlib import Path

from grid3d import Grid3D
from algorithms import bfs, dijkstra, astar


def main() -> None:
    parser = argparse.ArgumentParser(description='3D drone route planning comparison')
    parser.add_argument('--size', type=int, default=12, help='width and height (cells)')
    parser.add_argument('--depth', type=int, default=5, help='altitude layers')
    parser.add_argument('--density', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--environment', choices=('random', 'city'), default='random',
                        help='random scattered voxels or solid rectangular buildings')
    parser.add_argument('--buildings', type=int, default=24,
                        help='number of building-placement attempts for city maps')
    parser.add_argument('--footprint-max', type=int, default=4)
    parser.add_argument('--ascent-penalty', type=float, default=0.0,
                        help='extra cost for each upward move')
    parser.add_argument('--descent-penalty', type=float, default=0.0,
                        help='extra cost for each downward move')
    parser.add_argument('--weighted', action='store_true', help='assign some cells costs 2 to 5')
    parser.add_argument('--plot', type=Path, help='save three-panel 3D PNG comparison')
    parser.add_argument('--show-explored', action='store_true', help='show translucent visited nodes in plot')
    parser.add_argument('--gif', type=Path, help='save a GIF following one final route')
    parser.add_argument('--gif-algorithm', choices=('BFS', 'Dijkstra', 'A*'),default='A*')
    args = parser.parse_args()

    if args.environment == 'city':
        z = 1 if args.depth > 1 else 0
        start = (0, 0, z)
        goal = (args.size - 1, args.size - 1, z)
        grid = Grid3D.city(args.size, args.size, args.depth,
                           building_count=args.buildings, seed=args.seed,
                           footprint_max=args.footprint_max,
                           min_building_height=1,
                           start=start, goal=goal, weighted=args.weighted,
                           ascent_penalty=args.ascent_penalty,
                           descent_penalty=args.descent_penalty)
    else:
        start = (0, 0, 0)
        goal = (args.size - 1, args.size - 1, args.depth - 1)
        grid = Grid3D.random(args.size, args.size, args.depth, args.density,
                             seed=args.seed, start=start, goal=goal,
                             weighted=args.weighted,
                             ascent_penalty=args.ascent_penalty,
                             descent_penalty=args.descent_penalty)
    print(f'Grid {args.size} x {args.size} x {args.depth}; '
          f'obstacles={len(grid.obstacles)}; environment={args.environment}; '
          f'weighted={args.weighted}; ascent={args.ascent_penalty:g}; descent={args.descent_penalty:g}')
    print(f'From {start} to {goal}')
    print(f'{"Algorithm":<12} {"Found":<7} {"Steps":>6} {"Cost":>8} '
          f'{"Expanded":>9} {"PeakQ":>7} {"Time(ms)":>11} {"PeakKiB":>10}')
    results = []
    for algorithm in (bfs, dijkstra, astar):
        trace_start()
        t0 = perf_counter()
        result = algorithm(grid, start, goal)
        elapsed = (perf_counter() - t0) * 1000
        _, peak = get_traced_memory()
        trace_stop()
        print(f'{result.algorithm:<12} {str(result.found):<7} '
              f'{max(0,len(result.path)-1):>6} {result.path_cost:>8.1f} '
              f'{result.explored_nodes:>9} {result.max_frontier:>7} '
              f'{elapsed:>11.3f} {peak/1024:>10.1f}')
        results.append(result)
    print('Single-run elapsed times include tracemalloc overhead; use benchmark.py for timing analysis.')

    if args.plot or args.gif:
        # Re-run without profiler to record explored nodes solely for visualization.
        from visualize import save_comparison, save_path_animation
        if args.plot:
            if args.show_explored:
                visual_results = [fn(grid,start,goal,record_exploration=True)
                                  for fn in (bfs,dijkstra,astar)]
            else:
                visual_results = results
            path = save_comparison(grid,start,goal,visual_results,args.plot,
                                   show_explored=args.show_explored)
            print('Saved comparison:',path.resolve())
        if args.gif:
            selected = next(r for r in results if r.algorithm == args.gif_algorithm)
            if not selected.found:
                print('No route exists; skipping GIF.')
            else:
                path = save_path_animation(grid,start,goal,selected,args.gif)
                print('Saved animation:',path.resolve())


if __name__ == '__main__':
    main()
