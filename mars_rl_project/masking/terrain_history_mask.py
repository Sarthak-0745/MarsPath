"""
terrain_history_mask.py

Project 2b: layered terrain-safety + history-aware action masking.

Project 2a's results showed cycle rate hit 0.0% everywhere (masking
structurally fixed cycling, as intended) but collision rate INCREASED
for 5 of 6 configs. Mechanism: the rover's 13x13 local patch already
shows which immediate neighbor cells are impassable, but history
masking only removed the "safe" option of re-treading known ground --
it didn't stop the agent from being pushed into a *new* cell that
happens to be an obstacle, which it would previously have avoided by
cycling instead.

TerrainHistoryActionMaskWrapper fixes the ordering: terrain safety is
now a hard constraint that's ALWAYS enforced (never relaxed), and the
history mask only chooses among the actions that are already
terrain-safe. Collision should now only be forced in the genuine
deadlock case (surrounded by obstacles/grid edges on every side), which
masking of any kind can't fix -- that's an unwinnable position
regardless of policy.

Subclasses HistoryActionMaskWrapper to reuse its reset()/step()/deque
bookkeeping; only `_compute_mask()` changes.
"""

from __future__ import annotations

import numpy as np

from mars_rl_project.environments.terrain_generator import IMPASSABLE
from mars_rl_project.masking.history_mask import HistoryActionMaskWrapper, _ACTIONS, N_ACTIONS


class TerrainHistoryActionMaskWrapper(HistoryActionMaskWrapper):
    """Same interface as HistoryActionMaskWrapper (action_masks(),
    info["action_mask"], all_masked_events, total_steps) plus one new
    diagnostic: `deadlock_events` -- counts steps where NO terrain-safe
    action existed at all (a true dead end), as opposed to
    `all_masked_events`, which now only fires when every terrain-safe
    action happens to also be recently-visited.
    """

    def __init__(self, env, history_len: int = 15):
        super().__init__(env, history_len=history_len)
        self.deadlock_events = 0

    def _terrain_safe_mask(self) -> np.ndarray:
        pos = self.unwrapped._pos
        grid = self.unwrapped._grid
        size = self.unwrapped.grid_size
        mask = np.ones(N_ACTIONS, dtype=bool)
        for a, (dr, dc) in _ACTIONS.items():
            nr, nc = pos[0] + dr, pos[1] + dc
            off_grid = not (0 <= nr < size and 0 <= nc < size)
            if off_grid or int(grid[nr, nc]) in IMPASSABLE:
                mask[a] = False
        return mask

    def _compute_mask(self) -> np.ndarray:
        pos = self.unwrapped._pos
        terrain_safe = self._terrain_safe_mask()
        visited_set = set(self._visited)

        # Valid this step = terrain-safe AND not recently visited.
        mask = np.array([
            terrain_safe[a] and (pos[0] + dr, pos[1] + dc) not in visited_set
            for a, (dr, dc) in _ACTIONS.items()
        ])

        if mask.any():
            return mask

        if terrain_safe.any():
            # Every terrain-safe destination is also recently-visited --
            # relax the HISTORY constraint only, same fallback rule as
            # Project 2a (least-recently-visited), but restricted to
            # terrain-safe candidates so we never fall back into a
            # known obstacle.
            self.all_masked_events += 1
            visited_list = list(self._visited)
            candidates = np.flatnonzero(terrain_safe)
            recency = {
                a: visited_list.index((pos[0] + _ACTIONS[a][0], pos[1] + _ACTIONS[a][1]))
                for a in candidates
            }
            best_action = min(recency, key=recency.get)
            mask = np.zeros(N_ACTIONS, dtype=bool)
            mask[best_action] = True
            return mask

        # True deadlock: every one of the 8 neighbors is off-grid or an
        # obstacle. No masking policy can prevent a collision here --
        # it's an unwinnable position. Unmask everything so the episode
        # can proceed (and terminate via the env's own collision logic)
        # rather than the wrapper deadlocking training.
        self.deadlock_events += 1
        return np.ones(N_ACTIONS, dtype=bool)
