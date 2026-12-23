"""
maskable_dqn.py

Stable-Baselines3 has no native action-masking support for DQN (only
sb3-contrib's MaskablePPO exists, and that machinery is on-policy-only).
This module adds it, scoped as narrowly as possible so it stays
correct against SB3 2.9's actual internals rather than a plausible-looking
reimplementation.

What IS masked
---------------
- Action *selection* at every decision point during training rollouts,
  including the random warm-up phase before `learning_starts` (both
  overridden below) -- so masked-invalid transitions never even enter
  the replay buffer.
- Action selection at inference time (`model.predict(..., action_masks=)`),
  matching sb3-contrib's MaskablePPO API for consistency, so
  evaluate_on_real_terrain.py can call both algorithms the same way.
- The Bellman target's next-state max (train() override below), via
  MaskedDictReplayBuffer (masked_replay_buffer.py). This was originally
  left unmasked as a documented scoping simplification, but Project 2b
  showed that assumption doesn't hold once collisions become rare:
  train/loss diverged to ~1-1.5 million (vs. 0.17-0.93 in Project 2a)
  because bootstrap chains got much longer once episodes stopped ending
  quickly via collision, and the unmasked target's overestimation bias
  (bootstrapping off actions that were never actually explorable at
  that state) had far more room to compound. See
  masked_replay_buffer.py's docstring for the full mechanism.
"""

from __future__ import annotations

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import DQN

from mars_rl_project.masking.masked_replay_buffer import MaskedDictReplayBuffer


class MaskableDQN(DQN):
    """DQN with hard action masking at decision time AND a mask-aware
    Bellman target (via MaskedDictReplayBuffer, used automatically --
    no need to pass replay_buffer_class yourself).

    The training env (self.env, a VecEnv after SB3's internal wrapping)
    must expose an `action_masks()` method on every sub-env -- i.e. it
    should be built from HistoryActionMaskWrapper or
    TerrainHistoryActionMaskWrapper. Masks are fetched via
    `env_method("action_masks")`, which resolves through Monitor/etc.
    down to the wrapper instance via gymnasium's get_wrapper_attr.
    """

    def __init__(self, *args, **kwargs):
        # MarsTerrainEnv's observation space is always a Dict (terrain
        # patch + direction + distance), so MultiInputPolicy + a Dict
        # replay buffer is the only configuration this class is meant
        # for -- default to the mask-aware buffer unless the caller
        # explicitly overrides it.
        kwargs.setdefault("replay_buffer_class", MaskedDictReplayBuffer)
        super().__init__(*args, **kwargs)

    def predict(
        self,
        observation,
        state=None,
        episode_start=None,
        deterministic: bool = False,
        action_masks: np.ndarray | None = None,
    ):
        self.policy.set_training_mode(False)
        obs_tensor, vectorized_env = self.policy.obs_to_tensor(observation)

        with th.no_grad():
            q_values = self.q_net(obs_tensor)  # shape (batch, n_actions)
        q_values_np = q_values.cpu().numpy()

        if action_masks is None:
            # No mask supplied -> behave like vanilla DQN (fully unmasked).
            # Used only as a safety fallback; every call site in
            # train_dqn.py / evaluate_on_real_terrain.py passes real masks.
            masks = np.ones_like(q_values_np, dtype=bool)
        else:
            masks = np.atleast_2d(np.asarray(action_masks, dtype=bool))

        masked_q = np.where(masks, q_values_np, -np.inf)
        greedy_actions = masked_q.argmax(axis=1)

        if not deterministic and np.random.rand() < self.exploration_rate:
            # Epsilon-greedy exploration, but sampled only from valid actions
            # -- this is the discrete analogue of DQN.predict()'s own
            # epsilon-greedy branch, just constrained to the mask.
            action = np.array(
                [np.random.choice(np.flatnonzero(masks[i])) for i in range(masks.shape[0])]
            )
        else:
            action = greedy_actions

        if not vectorized_env:
            action = action[0]
        return action, state

    def _sample_action(self, learning_starts, action_noise=None, n_envs: int = 1):
        # Mirrors OffPolicyAlgorithm._sample_action, simplified for a
        # Discrete action space (no Box rescaling needed), but with masks
        # respected in BOTH the random warm-up branch and the policy
        # branch -- the warm-up branch is the one vanilla SB3 bypasses
        # `self.predict()` for, so it has to be handled separately here.
        action_masks = np.array(self.env.env_method("action_masks"))  # (n_envs, n_actions)

        if self.num_timesteps < learning_starts and not (self.use_sde and self.use_sde_at_warmup):
            unscaled_action = np.array(
                [np.random.choice(np.flatnonzero(action_masks[i])) for i in range(n_envs)]
            )
        else:
            assert self._last_obs is not None, "self._last_obs was not set"
            unscaled_action, _ = self.predict(
                self._last_obs, deterministic=False, action_masks=action_masks
            )

        # Discrete case: no rescaling, buffer_action == action (see
        # OffPolicyAlgorithm._sample_action's own `else` branch).
        action = unscaled_action
        buffer_action = action
        return action, buffer_action

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        # Copy of SB3 2.9's DQN.train(), with one change: next_q_values
        # is masked with next_action_masks (from MaskedDictReplayBuffer)
        # before taking max() over actions, so the TD target never
        # bootstraps off an action that wasn't actually available at
        # that next state. See this module's docstring / Project 2b for
        # why this fix was necessary (train/loss divergence).
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            with th.no_grad():
                next_q_values = self.q_net_target(replay_data.next_observations)
                # Mask-aware target (the fix): exclude actions that were
                # not actually available at the next state.
                invalid = ~replay_data.next_action_masks
                next_q_values = next_q_values.masked_fill(invalid, -1e8)
                next_q_values, _ = next_q_values.max(dim=1)
                next_q_values = next_q_values.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())

            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))
