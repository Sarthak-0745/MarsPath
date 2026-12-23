"""
test_history_len_on_traps.py

Quick, no-retraining diagnostic: region03_00 and region03_09 defeated
every one of the 6 Project 2b models with cycle periods of 16-20, all
just past history_len=15's window -- exactly what you'd expect if the
mask's blind spot is "any loop longer than the history window." This
re-runs the two trap maps at INFERENCE time only, sweeping history_len
higher (mismatched from what the model was trained under) to check
whether a wider window alone breaks the loop, before committing to a
full retrain with a larger history_len (Project 2c).

Note: this changes masking at eval time only, not training -- a policy
trained under history_len=15 may behave slightly differently than one
actually trained with a larger window (Project 2c would retrain to
match), but if a wider eval-time window alone clears these two maps,
that's strong evidence the mechanism is exactly the "loop period >
history_len" blind spot, and worth a full retrain to fix properly.

Run from the project root:
    python -m mars_rl_project.data_processing.test_history_len_on_traps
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

TRAP_MAP_NAMES = ["jezero_map_region03_00", "jezero_map_region03_09"]
HISTORY_LENS_TO_TEST = [0, 15, 20, 25, 30, 50, 200]  # 0 = terrain-safety only, no history constraint at all

CONFIGS = [
    {"name": "DQN Easy", "algo": "dqn", "difficulty": "easy"},
    {"name": "DQN Medium", "algo": "dqn", "difficulty": "medium"},
    {"name": "DQN Hard", "algo": "dqn", "difficulty": "hard"},
    {"name": "PPO Easy", "algo": "ppo", "difficulty": "easy"},
    {"name": "PPO Medium", "algo": "ppo", "difficulty": "medium"},
    {"name": "PPO Hard", "algo": "ppo", "difficulty": "hard"},
]


def run_one_episode(model, m: dict, history_len: int, max_steps: int = 200) -> dict:
    base_env = MarsTerrainEnv(grid_size=m["grid"].shape[0], max_steps=max_steps)
    env = TerrainHistoryActionMaskWrapper(base_env, history_len=history_len)
    obs, info = env.reset(options={"fixed_grid": m["grid"], "fixed_start": m["start"], "fixed_goal": m["goal"]})

    terminated = truncated = False
    while not (terminated or truncated):
        action_masks = get_action_masks(env)
        action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
        obs, reward, terminated, truncated, info = env.step(int(action))

    outcome = info["termination_reason"] or "timeout"
    return {"outcome": outcome, "steps": info["steps"]}


def main():
    maps = {m["name"]: m for m in load_maps(MAPS_DIR)}
    trap_maps = [maps[name] for name in TRAP_MAP_NAMES if name in maps]
    if not trap_maps:
        print(f"None of {TRAP_MAP_NAMES} found in {MAPS_DIR}")
        return

    for cfg in CONFIGS:
        model_path = MODEL_DIR / f"{cfg['algo']}_maskedterrain_{cfg['difficulty']}" / "final_model.zip"
        if not model_path.exists():
            print(f"{cfg['name']}: model not found at {model_path} -- skipping")
            continue

        model = ALGO_CLASSES[cfg["algo"]]["masked"].load(str(model_path))
        print(f"\n{cfg['name']}")
        for m in trap_maps:
            row = f"  {m['name']:<24}"
            for h in HISTORY_LENS_TO_TEST:
                r = run_one_episode(model, m, history_len=h)
                tag = "OK" if r["outcome"] == "success" else r["outcome"][:4]
                row += f" | H={h}:{tag}({r['steps']})"
            print(row)


if __name__ == "__main__":
    main()
