"""
shap_analysis_extended.py

Runs SHAP analysis for all 8 configurations:
- Baseline (unmasked) + 2b (layered masking)
- DQN/PPO × Medium/Hard

Produces a unified comparison table showing how attention patterns shift
from baseline → 2b for both algorithms.

Usage:
    python -m mars_rl_project.data_processing.shap_analysis_extended
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import pandas as pd
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.utils import obs_as_tensor

from mars_rl_project.environments import MarsTerrainEnv
from mars_rl_project.data_processing.evaluate_on_real_terrain import load_maps, detect_cycle
from mars_rl_project.masking.maskable_dqn import MaskableDQN
from sb3_contrib import MaskablePPO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ALGO_CLASSES = {
    "dqn": {"unmasked": DQN, "masked": MaskableDQN},
    "ppo": {"unmasked": PPO, "masked": MaskablePPO},
}


def collect_states(model, algo: str, maps: list, max_steps: int = 200, deterministic: bool = True, masked: bool = False):
    """
    Runs the policy (deterministic) on every map, recording every visited
    state's observation, the action actually taken, and which outcome
    ('success' / 'collision' / 'cycle' / 'timeout') the episode ended in.
    """
    env = MarsTerrainEnv(grid_size=maps[0]["grid"].shape[0], max_steps=max_steps)
    records = []

    for m in maps:
        obs, info = env.reset(options={"fixed_grid": m["grid"], "fixed_start": m["start"], "fixed_goal": m["goal"]})
        path = [m["start"]]
        episode_obs_actions = []
        terminated = truncated = False
        while not (terminated or truncated):
            if masked:
                # For masked models, we need to get action masks
                try:
                    action_masks = env.action_masks()
                    action, _ = model.predict(obs, deterministic=deterministic, action_masks=action_masks)
                except:
                    # Fallback if action_masks not available
                    action, _ = model.predict(obs, deterministic=deterministic)
            else:
                action, _ = model.predict(obs, deterministic=deterministic)
            episode_obs_actions.append((obs, int(action)))
            obs, reward, terminated, truncated, info = env.step(int(action))
            path.append(info["position"])

        outcome = info["termination_reason"] or "timeout"
        if outcome == "timeout" and detect_cycle(path) is not None:
            outcome = "cycle"

        for o, a in episode_obs_actions:
            records.append({"obs": o, "action": a, "outcome": outcome})

    return records


def build_score_fn(model, algo: str, device: str):
    """
    Returns score(obs_dict, action) -> scalar: DQN's Q-value for `action`,
    or PPO's policy probability for `action`.
    """
    def to_batch(obs_dict):
        return {k: obs_as_tensor(np.expand_dims(v, 0), device) for k, v in obs_dict.items()}

    if algo == "dqn":
        def score(obs_dict, action):
            with torch.no_grad():
                q_values = model.q_net(to_batch(obs_dict))
            return float(q_values[0, action].cpu().numpy())
    else:  # ppo
        def score(obs_dict, action):
            with torch.no_grad():
                dist = model.policy.get_distribution(to_batch(obs_dict))
                probs = dist.distribution.probs
            return float(probs[0, action].cpu().numpy())
    return score


def shapley_for_state(obs, action, score_fn, background_patch, background_dir, background_dist):
    """
    Exact Shapley values for the 3 grouped features via KernelExplainer.
    """
    def make_obs(patch_on, dir_on, dist_on):
        return {
            "terrain_patch": obs["terrain_patch"] if patch_on else background_patch,
            "direction_to_goal": obs["direction_to_goal"] if dir_on else background_dir,
            "distance_to_goal": obs["distance_to_goal"] if dist_on else background_dist,
        }

    def f(X):
        out = np.zeros(len(X))
        for i, row in enumerate(X):
            patch_on, dir_on, dist_on = row
            out[i] = score_fn(make_obs(patch_on, dir_on, dist_on), action)
        return out

    background = np.zeros((1, 3))
    explainer = shap.KernelExplainer(f, background)
    query = np.ones((1, 3))
    sv = explainer.shap_values(query, silent=True, nsamples="auto")
    return np.array(sv).flatten()


def run_shap_analysis(model_path, algo, condition, difficulty, maps, output_dir, n_states=150, seed=0):
    """Run SHAP for a single model and return aggregated results."""
    print(f"\n{'='*60}")
    print(f"Running SHAP: {condition} {algo.upper()} {difficulty}")
    print(f"Model: {model_path}")
    print(f"{'='*60}")

    masked = condition == "2b"
    model_class = ALGO_CLASSES[algo]["masked" if masked else "unmasked"]
    model = model_class.load(str(model_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    records = collect_states(model, algo, maps, deterministic=True, masked=masked)
    print(f"Collected {len(records)} states")

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(records), size=min(n_states, len(records)), replace=False)
    sampled = [records[i] for i in sample_idx]

    background_patch = np.mean([r["obs"]["terrain_patch"] for r in records], axis=0)
    background_dir = np.mean([r["obs"]["direction_to_goal"] for r in records], axis=0)
    background_dist = np.mean([r["obs"]["distance_to_goal"] for r in records], axis=0)

    score_fn = build_score_fn(model, algo, device)

    results = []
    for i, r in enumerate(sampled):
        sv = shapley_for_state(r["obs"], r["action"], score_fn, background_patch, background_dir, background_dist)
        results.append({"outcome": r["outcome"], "patch": sv[0], "direction": sv[1], "distance": sv[2]})

    # Aggregate by outcome
    outcomes = sorted(set(r["outcome"] for r in results))
    groups = ["patch", "direction", "distance"]
    agg = {o: {g: [] for g in groups} for o in outcomes}
    for r in results:
        for g in groups:
            agg[r["outcome"]][g].append(abs(r[g]))

    summary = {
        "condition": condition,
        "algo": algo,
        "difficulty": difficulty,
        "outcomes": outcomes,
        "agg": agg
    }

    # Print summary
    print(f"\nMean |SHAP value| by feature group and outcome -- {condition} {algo.upper()} {difficulty}")
    print(f"{'Outcome':<12}{'N':>5}{'Patch':>12}{'Direction':>12}{'Distance':>12}{'Dir/Patch':>12}")
    for o in outcomes:
        n = len(agg[o]["patch"])
        patch_mean = np.mean(agg[o]["patch"]) if agg[o]["patch"] else 0.0
        dir_mean = np.mean(agg[o]["direction"]) if agg[o]["direction"] else 0.0
        dist_mean = np.mean(agg[o]["distance"]) if agg[o]["distance"] else 0.0
        ratio = dir_mean / patch_mean if patch_mean > 1e-8 else 0.0
        print(f"{o:<12}{n:>5}{patch_mean:>12.4f}{dir_mean:>12.4f}{dist_mean:>12.4f}{ratio:>12.2f}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Extended SHAP analysis for all configs")
    parser.add_argument("--n-states", type=int, default=150, help="States to sample per model")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "shap_extended")
    parser.add_argument("--maps-dir", type=Path, default=PROJECT_ROOT / "data" / "processed_full")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading maps...")
    maps = load_maps(args.maps_dir)
    print(f"Loaded {len(maps)} maps")

    # Define the 8 configurations
    configs = [
    # Baseline (unmasked) — using lr_half versions
    (PROJECT_ROOT / "models" / "dqn_medium_lr_half" / "final_model.zip", "dqn", "baseline", "medium"),
    (PROJECT_ROOT / "models" / "dqn_hard_lr_half" / "final_model.zip", "dqn", "baseline", "hard"),
    (PROJECT_ROOT / "models" / "ppo_medium" / "final_model.zip", "ppo", "baseline", "medium"),
    (PROJECT_ROOT / "models" / "ppo_hard" / "final_model.zip", "ppo", "baseline", "hard"),
    # 2b (layered masking) — seed 0
    (PROJECT_ROOT / "models" / "dqn_maskedterrain_medium_seed0" / "final_model.zip", "dqn", "2b", "medium"),
    (PROJECT_ROOT / "models" / "dqn_maskedterrain_hard_seed0" / "final_model.zip", "dqn", "2b", "hard"),
    (PROJECT_ROOT / "models" / "ppo_maskedterrain_medium_seed0" / "final_model.zip", "ppo", "2b", "medium"),
    (PROJECT_ROOT / "models" / "ppo_maskedterrain_hard_seed0" / "final_model.zip", "ppo", "2b", "hard"),
]

    results = []
    for model_path, algo, condition, difficulty in configs:
        if not model_path.exists():
            print(f"WARNING: Model not found: {model_path}")
            continue
        summary = run_shap_analysis(model_path, algo, condition, difficulty, maps, args.output_dir, args.n_states, args.seed)
        results.append(summary)

    # Generate unified comparison table
    print("\n" + "="*80)
    print("UNIFIED COMPARISON TABLE: Direction-to-Patch Ratio by Condition")
    print("="*80)

    table_data = []
    for r in results:
        condition = r["condition"]
        algo = r["algo"].upper()
        difficulty = r["difficulty"]
        for outcome in r["outcomes"]:
            patch_mean = np.mean(r["agg"][outcome]["patch"]) if r["agg"][outcome]["patch"] else 0.0
            dir_mean = np.mean(r["agg"][outcome]["direction"]) if r["agg"][outcome]["direction"] else 0.0
            ratio = dir_mean / patch_mean if patch_mean > 1e-8 else 0.0
            table_data.append({
                "Condition": condition,
                "Algorithm": algo,
                "Difficulty": difficulty,
                "Outcome": outcome,
                "N": len(r["agg"][outcome]["patch"]),
                "Patch": patch_mean,
                "Direction": dir_mean,
                "Dir/Patch Ratio": ratio
            })

    df = pd.DataFrame(table_data)
    # Pivot for cleaner display
    pivot = df.pivot_table(
        index=["Condition", "Algorithm", "Difficulty"],
        columns="Outcome",
        values="Dir/Patch Ratio"
    ).round(2)
    print("\nDirection-to-Patch Ratio by Condition and Outcome:")
    print(pivot)

    # Save results
    csv_path = args.output_dir / "shap_comparison_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved detailed results to: {csv_path}")

    pivot_path = args.output_dir / "shap_pivot_table.csv"
    pivot.to_csv(pivot_path)
    print(f"Saved pivot table to: {pivot_path}")

    print("\nSHAP analysis complete!")


if __name__ == "__main__":
    main()