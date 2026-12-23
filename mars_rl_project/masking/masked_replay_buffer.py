"""
masked_replay_buffer.py

Fixes a real training-divergence bug found while running Project 2b:
MaskableDQN's TD target (computed inside stable_baselines3's own
DQN.train(), which was deliberately left un-overridden -- see
maskable_dqn.py's original docstring, which flagged this exact tradeoff
as a known scoping limitation) bootstraps from next-state Q-values
WITHOUT excluding actions that are actually masked-invalid at that next
state. Under Project 2a's history-only masking, frequent
collision-terminated episodes kept bootstrap chains short and the bias
in check (train/loss stayed at 0.17-0.93 across all three DQN runs).
Under Project 2b's terrain+history masking, collisions are nearly
eliminated, so almost every episode now runs the full 200-step horizon
with no terminal reward -- bootstrap chains got much longer, and the
unmasked target's overestimation bias (bootstrapping off actions that
were never actually explorable, since they're always masked out
whenever that state occurs) compounded into outright divergence:
train/loss reached ~1-1.5 MILLION on identical architecture/
hyperparameters. PPO was unaffected because it doesn't bootstrap a TD
target the same way (GAE over full rollouts), which is why only DQN
broke.

Fix: store the NEXT-state action mask alongside every transition (free
to obtain -- HistoryActionMaskWrapper/TerrainHistoryActionMaskWrapper
already write it to info["action_mask"] after every step(), and that
IS the mask for the state the transition lands in) and have
MaskableDQN.train() apply it before taking the target's max, so the
Bellman target is never computed over an action the agent could not
actually have taken next.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import numpy as np
import torch as th
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.type_aliases import TensorDict
from stable_baselines3.common.vec_env import VecNormalize


class MaskedDictReplayBufferSamples(NamedTuple):
    observations: TensorDict
    actions: th.Tensor
    next_observations: TensorDict
    dones: th.Tensor
    rewards: th.Tensor
    next_action_masks: th.Tensor


class MaskedDictReplayBuffer(DictReplayBuffer):
    """Drop-in replacement for SB3's DictReplayBuffer (the one
    automatically used for Dict observation spaces, i.e. our
    MultiInputPolicy) that also stores the action mask valid AT each
    transition's next_observation. No env or wrapper changes needed --
    HistoryActionMaskWrapper and TerrainHistoryActionMaskWrapper already
    put that mask in info["action_mask"] on every step()."""

    def __init__(self, *args: Any, n_actions: int = 8, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.n_actions = n_actions
        self.next_action_masks = np.ones((self.buffer_size, self.n_envs, n_actions), dtype=bool)

    def add(
        self,
        obs: dict[str, np.ndarray],
        next_obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        idx = self.pos  # capture BEFORE super().add() advances/wraps self.pos
        super().add(obs, next_obs, action, reward, done, infos)
        for env_idx, info in enumerate(infos):
            mask = info.get("action_mask")
            self.next_action_masks[idx, env_idx] = mask if mask is not None else True

    def _get_samples(
        self, batch_inds: np.ndarray, env: Optional[VecNormalize] = None
    ) -> MaskedDictReplayBufferSamples:
        # Re-implements DictReplayBuffer._get_samples rather than calling
        # super() + re-deriving env_indices, because the base method
        # samples its own random env_indices internally and doesn't
        # expose them -- we need the SAME env_indices used for
        # next_observations to also index next_action_masks correctly.
        env_indices = np.random.randint(0, high=self.n_envs, size=(len(batch_inds),))

        obs_ = self._normalize_obs(
            {key: obs[batch_inds, env_indices, :] for key, obs in self.observations.items()}, env
        )
        next_obs_ = self._normalize_obs(
            {key: obs[batch_inds, env_indices, :] for key, obs in self.next_observations.items()}, env
        )
        observations = {key: self.to_torch(obs) for key, obs in obs_.items()}
        next_observations = {key: self.to_torch(obs) for key, obs in next_obs_.items()}

        return MaskedDictReplayBufferSamples(
            observations=observations,
            actions=self.to_torch(self.actions[batch_inds, env_indices]),
            next_observations=next_observations,
            dones=self.to_torch(
                self.dones[batch_inds, env_indices] * (1 - self.timeouts[batch_inds, env_indices])
            ).reshape(-1, 1),
            rewards=self.to_torch(self._normalize_reward(self.rewards[batch_inds, env_indices].reshape(-1, 1), env)),
            next_action_masks=self.to_torch(self.next_action_masks[batch_inds, env_indices]),
        )
