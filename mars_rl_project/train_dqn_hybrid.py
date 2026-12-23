"""
train_dqn_hybrid.py

Curriculum training for DQN: Phase 1 = history-only mask, Phase 2 = terrain+history mask.
Tests whether gradual introduction of terrain mask fixes DQN's collapse in Project 2b.

Added `--time-bonus` flag to optionally enable time-based reward shaping for faster goal reaching.

Usage (with time bonus):
    python -m mars_rl_project.train_dqn_hybrid --difficulty hard --time-bonus

Usage (without time bonus, original behavior):
    python -m mars_rl_project.train_dqn_hybrid --difficulty hard

Saves to:
    models/dqn_hybrid_{difficulty}/final_model.zip
"""

from __future__ import annotations
import argparse
from pathlib import Path

from stable_baselines3.common.monitor import Monitor

from mars_rl_project.environments import MarsTerrainEnv
from mars_rl_project.masking.history_mask import HistoryActionMaskWrapper
from mars_rl_project.masking.terrain_history_mask import TerrainHistoryActionMaskWrapper
from mars_rl_project.masking.maskable_dqn import MaskableDQN
from mars_rl_project.masking.eval_utils import MaskedDQNEvalCallback

try:
    import wandb
    from wandb.integration.sb3 import WandbCallback
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
MODEL_DIR = PROJECT_ROOT / "models"


def make_env(difficulty: str, max_steps: int, history_len: int, mask_mode: str, time_bonus: bool = False):
    """Factory for creating wrapped environments."""
    def _init():
        env = MarsTerrainEnv(difficulty=difficulty, max_steps=max_steps, time_bonus=time_bonus)
        if mask_mode == "history":
            env = HistoryActionMaskWrapper(env, history_len=history_len)
        elif mask_mode == "terrain":
            env = TerrainHistoryActionMaskWrapper(env, history_len=history_len)
        else:
            raise ValueError(f"Unknown mask_mode: {mask_mode}")
        return Monitor(env)
    return _init


def main():
    parser = argparse.ArgumentParser(description="Curriculum training: history-only then terrain+history")
    parser.add_argument("--difficulty", default="hard", choices=["easy", "medium", "hard"])
    parser.add_argument("--first-phase-steps", type=int, default=250_000,
                         help="Steps with history-only mask (default: 250k)")
    parser.add_argument("--second-phase-steps", type=int, default=250_000,
                         help="Steps with terrain+history mask (default: 250k)")
    parser.add_argument("--history-len", type=int, default=15)
    parser.add_argument("--time-bonus", action="store_true",
                         help="Enable time-based reward bonus for reaching the goal faster")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--dashboard", default="wandb", choices=["wandb", "tensorboard"])
    parser.add_argument("--wandb-project", default="marspath")
    args = parser.parse_args()

    use_wandb = args.dashboard == "wandb" and WANDB_AVAILABLE

    total_timesteps = args.first_phase_steps + args.second_phase_steps
    run_name = args.run_name or f"dqn_hybrid_{args.difficulty}"
    if args.time_bonus:
        run_name = f"{run_name}_timebonus"
    run_log_dir = LOG_DIR / run_name
    run_model_dir = MODEL_DIR / run_name
    run_log_dir.mkdir(parents=True, exist_ok=True)
    run_model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"HYBRID CURRICULUM TRAINING: {args.difficulty}")
    print(f"  Time Bonus: {'ON' if args.time_bonus else 'OFF'}")
    print(f"  Phase 1 (history-only): {args.first_phase_steps:,} steps")
    print(f"  Phase 2 (terrain+history): {args.second_phase_steps:,} steps")
    print(f"  Total: {total_timesteps:,} steps")
    print("=" * 60)

    # ---- Phase 1: History-only mask ----
    print("\n--- Phase 1: History-only mask ---")
    train_env = make_env(args.difficulty, 200, args.history_len, "history", args.time_bonus)()
    eval_env = make_env(args.difficulty, 200, args.history_len, "history", args.time_bonus)()

    model = MaskableDQN(
        policy="MultiInputPolicy",
        env=train_env,
        learning_rate=5e-5,
        buffer_size=100_000,
        learning_starts=5_000,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=500,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
        verbose=1,
        tensorboard_log=str(LOG_DIR),
        device="auto",
    )

    eval_callback = MaskedDQNEvalCallback(
        eval_env,
        best_model_save_path=str(run_model_dir / "best_phase1"),
        log_path=str(run_log_dir),
        eval_freq=args.eval_freq,
        n_eval_episodes=20,
        deterministic=True,
    )

    print(f"Phase 1: Training for {args.first_phase_steps:,} steps with history-only mask...")
    model.learn(
        total_timesteps=args.first_phase_steps,
        callback=eval_callback,
        tb_log_name=f"{run_name}_phase1",
        progress_bar=True,
    )

    # Save Phase 1 model
    phase1_path = run_model_dir / "phase1_model"
    model.save(str(phase1_path))
    print(f"Phase 1 model saved to {phase1_path}.zip")

    # ---- Phase 2: Terrain+history mask ----
    print("\n--- Phase 2: Terrain+history mask ---")

    train_env_phase2 = make_env(args.difficulty, 200, args.history_len, "terrain", args.time_bonus)()
    eval_env_phase2 = make_env(args.difficulty, 200, args.history_len, "terrain", args.time_bonus)()

    model.set_env(train_env_phase2)

    eval_callback_phase2 = MaskedDQNEvalCallback(
        eval_env_phase2,
        best_model_save_path=str(run_model_dir / "best_phase2"),
        log_path=str(run_log_dir),
        eval_freq=args.eval_freq,
        n_eval_episodes=20,
        deterministic=True,
    )

    print(f"Phase 2: Training for {args.second_phase_steps:,} steps with terrain+history mask...")
    model.learn(
        total_timesteps=args.second_phase_steps,
        callback=eval_callback_phase2,
        tb_log_name=f"{run_name}_phase2",
        progress_bar=True,
        reset_num_timesteps=False,
    )

    final_path = run_model_dir / "final_model"
    model.save(str(final_path))
    print(f"\nTraining complete. Final model saved to {final_path}.zip")

    # Diagnostic: fallback rates
    try:
        all_masked = train_env_phase2.get_wrapper_attr("all_masked_events")
        total_steps = train_env_phase2.get_wrapper_attr("total_steps")
        rate = (all_masked / total_steps * 100) if total_steps else 0.0
        print(f"All-actions-masked fallback (Phase 2): {all_masked}/{total_steps} steps ({rate:.3f}%)")
    except:
        pass

    try:
        deadlocks = train_env_phase2.get_wrapper_attr("deadlock_events")
        total_steps = train_env_phase2.get_wrapper_attr("total_steps")
        deadlock_rate = (deadlocks / total_steps * 100) if total_steps else 0.0
        print(f"True deadlocks (Phase 2): {deadlocks}/{total_steps} steps ({deadlock_rate:.3f}%)")
    except:
        pass

    print(f"\nTo evaluate: python -m mars_rl_project.data_processing.evaluate_on_real_terrain --model {final_path}.zip --algo dqn --masked --terrain-mask --maps-dir data/processed_full")


if __name__ == "__main__":
    main()