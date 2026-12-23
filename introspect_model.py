import torch
from stable_baselines3 import DQN, PPO

# Load one model
model = DQN.load("D:/MarsPath/models/dqn_maskedterrain_hard_seed0/final_model.zip")

# Print architecture
print(model.policy)

# Count parameters
total_params = sum(p.numel() for p in model.policy.parameters())
trainable_params = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
print(f"Total params: {total_params:,}")
print(f"Trainable params: {trainable_params:,}")