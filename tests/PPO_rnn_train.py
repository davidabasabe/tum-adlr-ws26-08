import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.PPO import PPO_training_loop
from RL2.ValueNetwork import GRUValueNetwork
from RL2.PolicyNetwork import GRUPolicyNetwork
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import torch
import torch.nn as nn
import wandb
import numpy as np
import time
from pathlib import Path

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#######################################
##           ENV CREATION            ##
#######################################

# Training with continuous action space
n_envs = 100
envs = AsyncVectorEnv([lambda: gym.make("LunarLander-v3", continuous=True) for _ in range(n_envs)])

obs_space = envs.single_observation_space
act_space = envs.single_action_space

# Removing three obs dimensions to artificially create a POMDP
if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n - 3
else:
    in_features = obs_space.shape[0] - 3

if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

#######################################
##     HYPERPARAMETER DEFINITION     ##
#######################################

# GRU hyperparameters
hidden_size = 256
num_layers = 2

# Hyperparameters
gamma = 0.995 # Consider gamma impacts advantages in the long run
gae_lambda = 0.99 # Consider lambda impacts advantages in the long run
horizon = 1000 # Consider horizon length impacts advantages in the long run
iterations = 75
clip_epsilon = 0.2
entropy_coeff = 0.02
gradient_max_norm = 0.5

# Optimizer arguments
policy_optimizer_args = {
    "lr": 3e-4,
    "weight_decay": 0.0,
    "betas": (0.9, 0.999)
}

value_optimizer_args = {
    "lr": 3e-4,
    "weight_decay": 0.0,
    "betas": (0.9, 0.999)
}

num_epochs = 3
mini_batch_size = 10

#######################################
##         NETWORK CREATION          ##
#######################################

# Create GRU module for policy
policy_gru = nn.GRU(
    input_size=in_features,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True  # Important: expects (N, T, D)
)

# Create GRU-based policy network
policy_network = GRUPolicyNetwork(
    action_space=act_space,
    gru_net=policy_gru,
)
print("GRU Policy Network init worked")

# Create GRU module for value network
value_gru = nn.GRU(
    input_size=in_features,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

# Create GRU-based value network
value_network = GRUValueNetwork(gru_net=value_gru)
print("GRU Value Network init worked")


#######################################
##         W&B CONFIGURATION         ##
#######################################

# W&B Configuration
use_wandb = True
if use_wandb:
    wandb.init(
        project="rnn-ppo-lunar-lander",
        name="pomdp_recurrent-ppo-run",
        config={
            # Training hyperparameters
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "horizon": horizon,
            "iterations": iterations,
            "n_envs": n_envs,
            
            # Optimizer parameters
            "learning_rate": policy_optimizer_args["lr"],
            "mini_batch_size": mini_batch_size,
            "optimization_epochs": num_epochs,
            
            # Network architecture
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "network_type": "GRU",
            
            # Environment
            "env_name": "LunarLander-v3",
            "continuous": True,
            
            # PPO specific
            "clip_epsilon": clip_epsilon,
            "entropy_coeff": entropy_coeff,
            "gradient_max_norm": gradient_max_norm,
        },
        tags=["PPO", "LunarLander", "Continuous", "Recurrent"],
        notes="Recurrent PPO training on continuous LunarLander with GRU networks"
    )

#######################################
#  NETWORK INPUT CREATOR DEFINITION   #
#######################################

# Network input creator for recurrent networks (standard recurrent PPO)
def partial_obs_network_input_creator(obs, prev_actions, prev_rewards, prev_dones, 
                                  action_type, num_actions, device=None):
    """
    For standard recurrent PPO, we just return the observation.
    To make the lunar lander env a POMDP, we need to remove some observations that the
    RNNs would have to deduce from limited information, e.g. deduce velocities, linear and angular,
    from past known positions in time.
    Network input creator passes only positions x & y, angle, and whether lander's legs are touching the ground.
    """

    # dim 0: x pos | dim 1: y pos | dim 4: angle | dims 6 & 7: bools for left and right leg touching the ground
    # RNNs will have to deduce speed and acceleration (linear and angular) importance from partial obs and rewards
    dims_to_be_kept = [0, 1, 4, 6, 7]
    partial_obs = obs[:, dims_to_be_kept]
    return partial_obs

# Before training
print("Initial policy params sample:")
for name, param in list(policy_network.named_parameters())[:2]:
    print(f"{name}: {param.data.flatten()[:5]}")

#######################################
##          TRAINING LOOP            ##
#######################################

try:
    PPO_training_loop(
        env=envs,
        policy=policy_network,
        value_network=value_network,
        networks_are_recurrent=True,  # ✅ Changed to True for GRU networks
        horizon=horizon,
        clip_epsilon=clip_epsilon,
        num_epochs=num_epochs,
        mini_batch_size=mini_batch_size,
        entropy_coeff=entropy_coeff,
        gradient_max_norm=gradient_max_norm,
        gamma=gamma,
        gae_lambda=gae_lambda,
        network_input_creator=partial_obs_network_input_creator,
        policy_optimizer_args=policy_optimizer_args,
        value_optimizer_args=value_optimizer_args,
        device=device,
        use_wandb=use_wandb,
        iterations=iterations
    )
            
except KeyboardInterrupt:
    print("\nTraining interrupted by user")
finally:
    if use_wandb:
        wandb.finish()
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    directory = Path(f"models/gru_pomdp_{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    policy_name = 'policy.pth'
    value_net_name = 'value_function.pth'
    model_name = 'recurrent_ppo_gru'
    if model_name:
        policy_name = model_name + '_policy.pth'
        value_net_name = model_name + '_value_function.pth'
    torch.save(policy_network.state_dict(), f"models/gru_pomdp_{timestamp}/{policy_name}")
    torch.save(value_network.state_dict(), f"models/gru_pomdp_{timestamp}/{value_net_name}")
    print("Training completed")

# After training  
print("\nFinal policy params sample:")
for name, param in list(policy_network.named_parameters())[:2]:
    print(f"{name}: {param.data.flatten()[:5]}")

#######################################
##          EVALUATION LOOP          ##
#######################################

# Evaluation
print("\n=== Starting Evaluation ===")
policy_network.eval()
render_env = gym.make("LunarLander-v3", render_mode="human", continuous=True)

eval_episodes = 5
episode_rewards = []

for episode in range(eval_episodes):
    obs, _ = render_env.reset()
    episode_reward = 0
    done = False
    
    # ✅ Reset hidden state at the start of each episode
    policy_network.reset_hidden_state(batch_size=1, device=device)
    
    while not done:
        # Convert obs to tensor
        obs_tensor = torch.from_numpy(obs).float().to(device)
        pomdp_inputs = partial_obs_network_input_creator(obs_tensor, None, None, None, None, None)
        
        # Get deterministic action
        with torch.no_grad():
            action = policy_network.get_deterministic_argmax_action(pomdp_inputs)
        
        next_obs, reward, terminated, truncated, info = render_env.step(action)
        episode_reward += reward
        done = terminated or truncated
        
        if not done:
            obs = next_obs
        
        render_env.render()
    
    episode_rewards.append(episode_reward)
    print(f"Episode {episode + 1}/{eval_episodes} - Reward: {episode_reward:.2f}")

print(f"\n=== Evaluation Results ===")
print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
print(f"Min Reward: {np.min(episode_rewards):.2f}")
print(f"Max Reward: {np.max(episode_rewards):.2f}")

render_env.close()