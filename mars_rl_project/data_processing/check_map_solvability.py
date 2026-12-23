"""
check_map_solvability.py

region03_00 failed to reach the goal under EVERY model and EVERY
masking configuration tested (including H=0, i.e. terrain-safety-only,
zero revisit-avoidance) -- so the failure isn't a masking-design
artifact. Before concluding it's a genuine shared policy weakness,
rule out the more mundane explanation: the map itself might have no
valid terrain-safe path from start to goal at all (a data/generation
issue), which would make it unsolvable by ANY policy, trained or not.

This runs a plain BFS over each map's grid (8-connected, blocking only
IMPASSABLE cells -- the same connectivity rule MarsTerrainEnv itself
uses, no RL, no masking, no policy) from start to goal, and reports:
  - whether a path exists at all
  - the shortest possible path length if so (compare this to 200,
    the env's max_steps, and to whatever the trained models' failed
    episodes actually did)

Run across all 50 maps, not just the two flagged ones, since a broken
map-generation edge case might be hiding in other "successful" runs
too (e.g. solvable but only barely, near the 200-step ceiling).

Run from the project root:
    python -m mars_rl_project.data_processing.check_map_solvability
"""

from __future__ import annotations
from collections import deque as bfs_deque
from pathlib import Path

from mars_rl_project.environments.terrain_generator import IMPASSABLE
from mars_rl_project.masking.history_mask import _ACTIONS
from mars_rl_project.data_processing.evaluate_on_real_terrain import load_maps

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MAPS_DIR = PROJECT_ROOT / "data" / "processed_full"


def bfs_shortest_path(grid, start: tuple, goal: tuple) -> int | None:
    """8-connected BFS, blocking only IMPASSABLE cells -- same
    connectivity MarsTerrainEnv itself uses for collision detection.
    Returns shortest path length in steps, or None if unreachable."""
    size = grid.shape[0]
    if start == goal:
        return 0

    visited = {start}
    frontier = bfs_deque([(start, 0)])
    while frontier:
        (r, c), dist = frontier.popleft()
        for dr, dc in _ACTIONS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < size and 0 <= nc < size):
                continue
            if int(grid[nr, nc]) in IMPASSABLE:
                continue
            if (nr, nc) in visited:
                continue
            if (nr, nc) == goal:
                return dist + 1
            visited.add((nr, nc))
            frontier.append(((nr, nc), dist + 1))
    return None


def main():
    maps = load_maps(MAPS_DIR)
    print(f"Checking solvability of {len(maps)} maps (pure BFS, no RL/masking involved)\n")

    unsolvable = []
    tight = []  # solvable but shortest path uses most of the 200-step budget
    for m in maps:
        shortest = bfs_shortest_path(m["grid"], m["start"], m["goal"])
        if shortest is None:
            unsolvable.append(m["name"])
            print(f"  {m['name']:<28} UNREACHABLE -- no terrain-safe path exists from start to goal")
        elif shortest > 150:
            tight.append((m["name"], shortest))
            print(f"  {m['name']:<28} solvable, but shortest path = {shortest} steps (close to the 200-step cap)")

    print(f"\n{len(unsolvable)}/{len(maps)} maps have NO valid path at all (start/goal genuinely disconnected)")
    print(f"{len(tight)}/{len(maps)} solvable maps have a shortest path over 150 steps (little margin for any "
          f"detour a masking policy might be forced into)")

    if unsolvable:
        print("\nUnreachable maps:")
        for name in unsolvable:
            print(f"  {name}")


if __name__ == "__main__":
    main()
