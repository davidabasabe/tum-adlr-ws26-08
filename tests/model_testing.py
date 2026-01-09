import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.PPO_old import PPO
from RL2.ValueNetwork import ValueNetwork
from RL2.PolicyNetwork import PolicyNetwork
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import torch
import torch.nn as nn
import wandb

optimizer_args = {
    "epochs": 10,
    "mini_batch_size": 256,
    "adam_stepsize": 5e-4
}

# Hyperparameters
gamma = 0.99
gae_lambda = 0.95
horizon = 750
iterations = 50

render_env = gym.make("LunarLander-v3", render_mode="human", continuous=True)

# Initialize PPO with W&B
ppo_test = PPO(
    env=render_env, 
    optimizer_args=optimizer_args,
    use_wandb=False,
    wandb_config=None,
)

ppo_test.load_minimal_model("fully_trained_lunar_lander")
ppo_test.set_mode("deploy")
obs, _ = render_env.reset()

eval_episodes = 20
for episode in range(eval_episodes):
    obs, _ = render_env.reset()
    episode_reward = 0
    done = False
    
    while not done:
        action = ppo_test.policy.get_deterministic_argmax_action(obs)
        next_obs, reward, terminated, truncated, info = render_env.step(action)
        episode_reward += reward
        done = terminated or truncated
        
        if done:
            print(f"Episode {episode + 1}/{eval_episodes} - Reward: {episode_reward:.2f}")
            obs, _ = render_env.reset()
        else:
            obs = next_obs
        
        render_env.render()

render_env.close()