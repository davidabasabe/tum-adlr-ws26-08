import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
import sys
import os
# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from RL2.PPO import PPO
from RL2.ValueNetwork import ValueNetwork
from RL2.PolicyNetwork import PolicyNetwork
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import torch
import torch.nn as nn
import wandb

# Training with continuous action space
n_envs = 1 #100
envs = AsyncVectorEnv([lambda: gym.make("LunarLander-v3", continuous=True) for _ in range(n_envs)])

obs_space = envs.single_observation_space
act_space = envs.single_action_space

if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n
else:
    in_features = obs_space.shape[0]

if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

num_hidden = 256

policy_hidden_one = nn.Linear(in_features, num_hidden)
policy_relu = nn.ReLU()
policy_hidden_two = nn.Linear(num_hidden, num_hidden)
policy_relu_two = nn.ReLU()
policy_hidden_layers = [policy_hidden_one, policy_relu, policy_hidden_two, policy_relu_two]
policy_hidden_network = nn.Sequential(*policy_hidden_layers)
policy_network = PolicyNetwork(obs_space, act_space, policy_hidden_network)
print("Policy Network init worked")

value_hidden_one = nn.Linear(in_features, num_hidden)
value_relu = nn.ReLU()
value_hidden_two = nn.Linear(num_hidden, num_hidden)
value_relu_two = nn.ReLU()
value_hidden_layers = [value_hidden_one, value_relu, value_hidden_two, value_relu_two]
value_network = ValueNetwork(obs_space, value_hidden_layers)

optimizer_args = {
    "epochs": 1, #10,
    "mini_batch_size": 1024,
    "adam_stepsize": 3e-4
}

# Hyperparameters
gamma = 0.99
gae_lambda = 0.95
horizon = 1000
iterations = 50

# W&B Configuration
wandb_config = {
    "project": "ppo-lunar-lander",  # Change this to your project name
    "name": "continuous-ppo-run",   # Run name
    "config": {
        # Training hyperparameters
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "horizon": horizon,
        "iterations": iterations,
        "n_envs": n_envs,
        
        # Optimizer parameters
        "learning_rate": optimizer_args["adam_stepsize"],
        "mini_batch_size": optimizer_args["mini_batch_size"],
        "optimization_epochs": optimizer_args["epochs"],
        
        # Network architecture
        "num_hidden": num_hidden,
        "hidden_layers": 2,
        "activation": "ReLU",
        
        # Environment
        "env_name": "LunarLander-v3",
        "continuous": True,
        
        # PPO specific
        "clip_epsilon": 0.2,
        "entropy_coeff": 0.02,
    },
    "tags": ["PPO", "LunarLander", "Continuous"],
    "notes": "PPO training on continuous LunarLander with vectorized environments"
}

# Initialize PPO with W&B
ppo_test = PPO(
    env=envs, 
    optimizer_args=optimizer_args,
    use_wandb=True,
    wandb_config=wandb_config
)

ppo_test.set_mode("train")
try:
    ppo_test.train(gamma, gae_lambda, horizon, iterations)
finally:
    # Always finish wandb even if training crashes
    ppo_test.save_minimal_model('final_step')
    ppo_test.finish_wandb()

#ppo_test.load_minimal_model("2025-12-08_10-55-47", model_name='best_performance')
ppo_test.set_mode("deploy")
render_env = gym.make("LunarLander-v3", render_mode="human", continuous=True)
obs, _ = render_env.reset()

eval_episodes = 1 #10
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