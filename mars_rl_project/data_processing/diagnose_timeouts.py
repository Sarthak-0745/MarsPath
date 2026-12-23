"""
diagnose_timeouts.py

Project 2b's remaining failures are almost entirely timeouts (4-8% per
config; cycle and collision are both 0%). This script drills into WHICH
real-terrain maps time out, for each of the 6 Project 2b models, and
characterizes each timeout along three axes:

  1. Final distance-to-goal at truncation -- close means the rover got
     near the goal and simply ran out of steps (a pacing/step-budget
     issue); far means it's genuinely lost/wandering (a policy issue).
  2. An EXTENDED cycle check (period up to 20, not detect_cycle's
     original max_period=6 used for the headline cycle-rate number).
     Cycle rate is reported as 0% under the 6-step check, but that
     check is blind to a longer-period loop -- worth ruling out before
     concluding these are "genuine" wandering timeouts.
  3. All-masked-fallback / deadlock events DURING that specific episode
     (diffed from the wrapper's cumulative counters before/after), to
     see whether timeouts correlate with the mask having to relax or
     hitting a true dead end.

Run from the project root:
    python -m mars_rl_project.data_processing.diagnose_timeouts
"""

from __future__ import annotations
from pathlib import Path

import numpy as np

from mars_rl_project.environments import MarsTerrainEnv
from mars_rl_project.masking.terrain_history_mask import TerrainHistoryActionMaskWrapper
from mars_rl_project.masking.eval_utils import get_action_masks
from mars_rl_project.data_processing.evaluate_on_real_terrain import ALGO_CLASSES, load_maps

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MAPS_DIR = PROJECT_ROOT / "data" / "processed_full"
HISTORY_LEN = 15

CONFIGS = [
    {"name": "DQN Easy", "algo": "dqn", "difficulty": "easy"},
    {"name": "DQN Medium", "algo": "dqn", "difficulty": "medium"},
    {"name": "DQN Hard", "algo": "dqn", "difficulty": "hard"},
    {"name": "PPO Easy", "algo": "ppo", "difficulty": "easy"},
    {"name": "PPO Medium", "algo": "ppo", "difficulty": "medium"},
    {"name": "PPO Hard", "algo": "ppo", "difficulty": "hard"},
]


def detect_cycle_extended(path: list, max_period: int = 20, min_repeats: int = 3) -> int | None:
    """Same logic as evaluate_on_real_terrain.detect_cycle, just with a
    wider max_period -- the headline cycle-rate metric uses max_period=6,
    this checks further before calling a timeout "genuine wandering"."""
    n = len(path)
    for period in range(1, max_period + 1):
        needed = period * min_repeats
        if n < needed:
            continue
        tail = path[-needed:]
        block = tail[-period:]
        if all(tail[i] == block[i % period] for i in range(needed)):
            return period
    return None


def diagnose_one(algo: str, difficulty: str, maps: list[dict], max_steps: int = 200) -> list[dict]:
    path_model = MODEL_DIR / f"{algo}_maskedterrain_{difficulty}" / "final_model.zip"
    if not path_model.exists():
        print(f"  WARNING: model not found at {path_model} -- skipping")
        return []

    model = ALGO_CLASSES[algo]["masked"].load(str(path_model))
    base_env = MarsTerrainEnv(grid_size=maps[0]["grid"].shape[0], max_steps=max_steps)
    env = TerrainHistoryActionMaskWrapper(base_env, history_len=HISTORY_LEN)

    timeouts = []
    for m in maps:
        masked_before = env.all_masked_events
        deadlock_before = env.deadlock_events

        obs, info = env.reset(options={
            "fixed_grid": m["grid"], "fixed_start": m["start"], "fixed_goal": m["goal"],
        })
        path = [m["start"]]
        terminated = truncated = False
        while not (terminated or truncated):
            action_masks = get_action_masks(env)
            action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
            obs, reward, terminated, truncated, info = env.step(int(action))
            path.append(info["position"])

        outcome = info["termination_reason"] or "timeout"
        if outcome != "timeout":
            continue

        final_pos = info["position"]
        goal = m["goal"]
        final_dist = float(np.hypot(final_pos[0] - goal[0], final_pos[1] - goal[1]))
        max_possible_dist = float(np.hypot(*m["grid"].shape))

        timeouts.append({
            "map": m["name"],
            "final_dist_to_goal": final_dist,
            "final_dist_pct_of_max": final_dist / max_possible_dist * 100,
            "extended_cycle_period": detect_cycle_extended(path),
            "all_masked_during_episode": env.all_masked_events - masked_before,
            "deadlocks_during_episode": env.deadlock_events - deadlock_before,
        })

    return timeouts


def main():
    if not MAPS_DIR.exists() or not list(MAPS_DIR.glob("*.npz")):
        raise FileNotFoundError(f"No .npz maps found in {MAPS_DIR}.")

    maps = load_maps(MAPS_DIR)
    print(f"Loaded {len(maps)} maps\n")

    for cfg in CONFIGS:
        print("=" * 80)
        print(cfg["name"])
        print("=" * 80)
        timeouts = diagnose_one(cfg["algo"], cfg["difficulty"], maps)

        if not timeouts:
            print("  (no timeouts, or model not found)")
            continue

        near_goal = [t for t in timeouts if t["final_dist_pct_of_max"] < 10]
        far_from_goal = [t for t in timeouts if t["final_dist_pct_of_max"] >= 10]
        long_cycles = [t for t in timeouts if t["extended_cycle_period"] is not None]

        print(f"  {len(timeouts)} timeout(s) out of {len(maps)} maps")
        print(f"  Ended NEAR goal (<10% of max map distance away): {len(near_goal)}")
        print(f"  Ended FAR from goal (>=10% away, likely lost):    {len(far_from_goal)}")
        print(f"  Longer-period cycle detected (period 7-20, missed by the headline "
              f"cycle-rate check): {len(long_cycles)}")

        for t in timeouts:
            cyc = f"cycle-{t['extended_cycle_period']}" if t["extended_cycle_period"] else "no cycle found"
            print(f"    {t['map']:<20} final_dist={t['final_dist_to_goal']:.1f} "
                  f"({t['final_dist_pct_of_max']:.1f}% of max)  {cyc}  "
                  f"mask_relax={t['all_masked_during_episode']}  deadlocks={t['deadlocks_during_episode']}")
        print()


if __name__ == "__main__":
    main()
