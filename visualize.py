"""Optional Matplotlib 3D visualizations for route planning.

Only this module requires Matplotlib (and Pillow for GIF export). The algorithms
and benchmarks otherwise use Python's standard library.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from grid3d import Grid3D, Position
from algorithms import SearchResult

COLORS = {'BFS': '#2563eb', 'Dijkstra': '#ea580c', 'A*': '#7c3aed'}


def _matplotlib():
    try:
        import matplotlib
        matplotlib.use('Agg')  # save files without needing a display
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as exc:
        raise SystemExit('Visualization requires Matplotlib: pip install -r requirements-visual.txt') from exc
    return plt, Poly3DCollection


def _visible_faces(obstacles: set[Position]):
    """Draw only exposed faces: O(B) for B blocked cells, <=6 faces per cell."""
    faces = []
    for x, y, z in sorted(obstacles):
        # Each face is a quadrilateral of the cube at (x,y,z).
        p000, p100 = (x,y,z), (x+1,y,z)
        p010, p110 = (x,y+1,z), (x+1,y+1,z)
        p001, p101 = (x,y,z+1), (x+1,y,z+1)
        p011, p111 = (x,y+1,z+1), (x+1,y+1,z+1)
        for neighbor, corners in (
            ((x-1,y,z), [p000,p010,p011,p001]),
            ((x+1,y,z), [p100,p110,p111,p101]),
            ((x,y-1,z), [p000,p100,p101,p001]),
            ((x,y+1,z), [p010,p110,p111,p011]),
            ((x,y,z-1), [p000,p100,p110,p010]),
            ((x,y,z+1), [p001,p101,p111,p011]),
        ):
            if neighbor not in obstacles:
                faces.append(corners)
    return faces


def _draw_environment(ax, grid: Grid3D, faces, start: Position, goal: Position,
                      *, show_explored: Iterable[Position] = ()) -> None:
    _, Poly3DCollection = _matplotlib()
    if faces:
        cubes = Poly3DCollection(faces, facecolors=(0.36, 0.45, 0.53, 0.24),
                                 edgecolors=(0.18, 0.24, 0.33, 0.12), linewidths=0.15)
        ax.add_collection3d(cubes)
    explored = list(show_explored)
    if explored:
        # Don't bury a small map in an opaque cloud of explored nodes.
        ax.scatter([x+0.5 for x,y,z in explored], [y+0.5 for x,y,z in explored],
                   [z+0.5 for x,y,z in explored], color='#16a34a', alpha=.12, s=6)
    for point, color, marker in ((start, '#059669', 'o'), (goal, '#dc2626', '*')):
        x,y,z = point
        ax.scatter([x+.5], [y+.5], [z+.5], s=110 if marker=='*' else 55,
                   c=color, marker=marker, depthshade=False, edgecolors='white', linewidths=.6)
    ax.set(xlim=(0,grid.width), ylim=(0,grid.height), zlim=(0,grid.depth),
           xlabel='X', ylabel='Y', zlabel='Z (altitude)')
    ax.set_box_aspect((grid.width,grid.height,max(grid.depth,1)), zoom=.84)
    ax.view_init(elev=25, azim=-59)
    ax.grid(True, alpha=.2)


def save_comparison(grid: Grid3D, start: Position, goal: Position,
                    results: list[SearchResult], destination: str | Path,
                    *, show_explored: bool = False) -> Path:
    """Save a static 3-panel comparison of BFS, Dijkstra and A*."""
    plt, _ = _matplotlib()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 5.8), constrained_layout=True)
    faces = _visible_faces(grid.obstacles)
    for i, result in enumerate(results, 1):
        ax = fig.add_subplot(1, len(results), i, projection='3d')
        _draw_environment(ax, grid, faces, start, goal,
                          show_explored=result.exploration_order if show_explored else ())
        if result.path:
            xs,ys,zs = zip(*[(x+.5,y+.5,z+.5) for x,y,z in result.path])
            ax.plot(xs, ys, zs, color=COLORS.get(result.algorithm,'#1d4ed8'),
                    linewidth=2.7, marker='.', markersize=3, zorder=10)
            detail = f'{len(result.path)-1} moves | cost {result.path_cost:g} | expanded {result.explored_nodes}'
        else:
            detail = f'No path | expanded {result.explored_nodes}'
        ax.set_title(f'{result.algorithm}\n{detail}', fontsize=11, pad=8)
    fig.suptitle(f'3D drone pathfinding | {grid.width}×{grid.height}×{grid.depth} '
                 f'| {len(grid.obstacles)} blocked cells', fontsize=14, weight='bold')
    fig.savefig(destination, dpi=155, facecolor='white')
    plt.close(fig)
    return destination


def save_path_animation(grid: Grid3D, start: Position, goal: Position,
                        result: SearchResult, destination: str | Path,
                        *, fps: int = 4) -> Path:
    """Export a GIF of the drone following a previously calculated route."""
    if not result.found:
        raise ValueError('Cannot animate a nonexistent route')
    plt, _ = _matplotlib()
    from matplotlib.animation import FuncAnimation, PillowWriter
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection='3d')
    _draw_environment(ax, grid, _visible_faces(grid.obstacles), start, goal)
    color = COLORS.get(result.algorithm, '#7c3aed')
    trace, = ax.plot([], [], [], color=color, linewidth=2.8)
    drone, = ax.plot([], [], [], marker='o', markersize=9, color='#0f766e', linestyle='')
    label = ax.text2D(.04, .96, '', transform=ax.transAxes, fontsize=11)

    def update(frame: int):
        path = result.path[:frame+1]
        coords = [(x+.5,y+.5,z+.5) for x,y,z in path]
        xs,ys,zs = zip(*coords)
        trace.set_data(xs, ys)
        trace.set_3d_properties(zs)
        drone.set_data([xs[-1]], [ys[-1]])
        drone.set_3d_properties([zs[-1]])
        label.set_text(f'{result.algorithm}  •  move {frame}/{len(result.path)-1}')
        return trace, drone, label

    ani = FuncAnimation(fig, update, frames=len(result.path), interval=1000/fps, blit=False)
    ani.save(destination, writer=PillowWriter(fps=fps), dpi=105)
    plt.close(fig)
    return destination


def save_altitude_tradeoff(grid_without_penalty: Grid3D,
                           grid_with_penalty: Grid3D,
                           start: Position, goal: Position,
                           destination: str | Path) -> Path:
    """Illustrate how climbing penalties can change the minimum-cost route.

    The two grids must have identical geometries; only directional penalties
    should differ. This is not a flight-dynamics or physical-energy model.
    """
    from algorithms import astar
    if (grid_without_penalty.obstacles != grid_with_penalty.obstacles or
            (grid_without_penalty.width, grid_without_penalty.height, grid_without_penalty.depth)
            != (grid_with_penalty.width, grid_with_penalty.height, grid_with_penalty.depth)):
        raise ValueError('Trade-off grids must have the same geometry')
    plt, _ = _matplotlib()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11, 5), layout='constrained')
    faces = _visible_faces(grid_without_penalty.obstacles)
    for i, grid in enumerate((grid_without_penalty, grid_with_penalty), start=1):
        result = astar(grid, start, goal)
        ax = fig.add_subplot(1, 2, i, projection='3d')
        _draw_environment(ax, grid, faces, start, goal)
        if result.path:
            xs, ys, zs = zip(*[(x + .5, y + .5, z + .5) for x, y, z in result.path])
            ax.plot(xs, ys, zs, linewidth=3.0, marker='o', markersize=3,
                    color='#1d4ed8' if i == 1 else '#c2410c')
        ax.set_title(f'A* | climb penalty {grid.ascent_penalty:g}\n'
                     f'{len(result.path) - 1} moves | cost {result.path_cost:g} | '
                     f'expanded {result.explored_nodes}', fontsize=11, pad=8)
    fig.suptitle('Shortest path versus altitude-aware lowest-cost path', fontsize=14,
                 weight='bold')
    fig.savefig(destination, dpi=155, facecolor='white')
    plt.close(fig)
    return destination
