"""
evaluate_multiseed_masked.py

Multi-seed replication of the Project 2a/2b masking results, matching
the original MarsPath study's protocol (5 seeds, mean +/- SD) rather
than the single-run-per-configuration results reported initially. Run
train_dqn.py / train_ppo.py once per seed (0-4) for each of the 12
masked configurations (6 difficulty/algorithm x {history-only,
terrain+history}) before running this script -- it does not train
anything itself, only evaluates whatever seed-suffixed models it finds.

Expects models at:
    models/{algo}_{masked|maskedterrain}_{difficulty}_seed{0..4}/final_model.zip

Run from the project root:
    python -m mars_rl_project.data_processing.evaluate_multiseed_masked
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from mars_rl_project.data_processing.evaluate_on_real_terrain import (
    ALGO_CLASSES, evaluate_model_on_maps, load_maps,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
MAPS_DIR = PROJECT_ROOT / "data" / "processed_full"
HISTORY_LEN = 15
SEEDS = [0, 1, 2, 3, 4]

CONFIGS = [
    {"name": "DQN Easy", "algo": "dqn", "difficulty": "easy"},
    {"name": "DQN Medium", "algo": "dqn", "difficulty": "medium"},
    {"name": "DQN Hard", "algo": "dqn", "difficulty": "hard"},
    {"name": "PPO Easy", "algo": "ppo", "difficulty": "easy"},
    {"name": "PPO Medium", "algo": "ppo", "difficulty": "medium"},
    {"name": "PPO Hard", "algo": "ppo", "difficulty": "hard"},
]


def model_path(algo: str, difficulty: str, terrain_mask: bool, seed: int) -> Path:
    prefix = f"{algo}_maskedterrain" if terrain_mask else f"{algo}_masked"
    return MODEL_DIR / f"{prefix}_{difficulty}_seed{seed}" / "final_model.zip"


def evaluate_across_seeds(algo: str, difficulty: str, terrain_mask: bool, maps: list[dict]) -> dict | None:
    """Evaluate every available seed for one configuration and return
    mean +/- SD for each metric, in the same units/scale as the
    original paper's Table 2 (percent, 0-100). Returns None (with a
    printed warning) if fewer than 2 seeds are found -- SD is not
    meaningful with only one run."""
    per_seed = {"success": [], "collision": [], "timeout": [], "cycle": [], "reward": []}
    found_seeds = []

    for seed in SEEDS:
        path = model_path(algo, difficulty, terrain_mask, seed)
        if not path.exists():
            continue
        model = ALGO_CLASSES[algo]["masked"].load(str(path))
        summary = evaluate_model_on_maps(model, maps, masked=True, history_len=HISTORY_LEN, terrain_mask=terrain_mask)
        per_seed["success"].append(summary["success_rate"] * 100)
        per_seed["collision"].append(summary["collision_rate"] * 100)
        per_seed["timeout"].append(summary["timeout_rate"] * 100)
        per_seed["cycle"].append(summary["cycle_rate"] * 100)
        per_seed["reward"].append(summary["mean_reward"])
        found_seeds.append(seed)

    if len(found_seeds) < 2:
        print(f"    WARNING: only {len(found_seeds)} seed(s) found ({found_seeds}) -- "
              f"need >=2 for a meaningful SD. Skipping.")
        return None

    if len(found_seeds) < len(SEEDS):
        missing = [s for s in SEEDS if s not in found_seeds]
        print(f"    NOTE: only {len(found_seeds)}/{len(SEEDS)} seeds found (missing {missing}) -- "
              f"reporting partial mean/SD, not the full 5-seed estimate.")

    return {
        metric: (float(np.mean(vals)), float(np.std(vals)))
        for metric, vals in per_seed.items()
    } | {"n_seeds": len(found_seeds)}


def fmt(mean_sd):
    return f"{mean_sd[0]:.1f} \u00b1 {mean_sd[1]:.1f}%"


def main():
    if not MAPS_DIR.exists() or not list(MAPS_DIR.glob("*.npz")):
        raise FileNotFoundError(f"No .npz maps found in {MAPS_DIR}.")
    maps = load_maps(MAPS_DIR)
    print(f"Loaded {len(maps)} maps\n")

    for terrain_mask, label in [(False, "History-Only Masking (Project 2a)"),
                                 (True, "Layered Terrain+History Masking (Project 2b)")]:
        print("=" * 90)
        print(label)
        print("=" * 90)

        rows = []
        for cfg in CONFIGS:
            print(f"\n{cfg['name']}")
            result = evaluate_across_seeds(cfg["algo"], cfg["difficulty"], terrain_mask, maps)
            if result is None:
                continue
            print(f"    Success: {fmt(result['success'])}  Collision: {fmt(result['collision'])}  "
                  f"Timeout: {fmt(result['timeout'])}  Cycle: {fmt(result['cycle'])}  "
                  f"(n={result['n_seeds']} seeds)")
            rows.append({
                "Model": cfg["name"],
                "Success": fmt(result["success"]),
                "Collision": fmt(result["collision"]),
                "Timeout": fmt(result["timeout"]),
                "Cycle": fmt(result["cycle"]),
                "Mean Reward": f"{result['reward'][0]:.2f} \u00b1 {result['reward'][1]:.2f}",
                "N Seeds": result["n_seeds"],
            })

        if rows:
            df = pd.DataFrame(rows).set_index("Model")
            print(f"\n{label} -- Table (mean +/- SD)")
            print(df.to_string())
            suffix = "layered" if terrain_mask else "history_only"
            out_path = PROJECT_ROOT / "results" / f"multiseed_{suffix}_masking.csv"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path)
            print(f"Saved to: {out_path}")
        print()


if __name__ == "__main__":
    main()
