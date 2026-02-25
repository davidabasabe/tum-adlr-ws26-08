import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.ValueNetwork import GRUValueNetwork
from RL2.PolicyNetwork import GRUPolicyNetwork
import torch
import torch.nn as nn
import numpy as np

#######################################
##         DEVICE & ENV SETUP        ##
#######################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create environment
render_env = gym.make("LunarLander-v3", render_mode="human", continuous=True)

obs_space = render_env.observation_space
act_space = render_env.action_space

# Get dimensions
if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n
else:
    in_features = obs_space.shape[0]

if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

#######################################
##         NETWORK CREATION          ##
#######################################

# GRU hyperparameters (must match training!)
hidden_size = 256
num_layers = 2

# Create GRU module for policy
policy_gru = nn.GRU(
    input_size=in_features,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

# Create GRU-based policy network
policy_network = GRUPolicyNetwork(
    action_space=act_space,
    gru_net=policy_gru,
)

print("GRU Policy Network initialized")

#######################################
##          LOAD TRAINED MODEL       ##
#######################################

# Update this path to your trained model
model_path = "models/gru_lunar_lander_solved_new_arch/recurrent_ppo_gru_policy.pth"

# Load the trained weights
policy_network.load_state_dict(torch.load(model_path, map_location=device))
policy_network.to(device)
policy_network.eval()

print(f"Loaded model from: {model_path}")

#######################################
##          EVALUATION LOOP          ##
#######################################

print("\n=== Starting Evaluation ===")

eval_episodes = 20
episode_rewards = []

for episode in range(eval_episodes):
    obs, _ = render_env.reset()
    episode_reward = 0
    done = False
    
    # Reset hidden state at the start of each episode
    policy_network.reset_hidden_state(batch_size=1, device=device)
    
    while not done:
        # Convert obs to tensor
        obs_tensor = torch.from_numpy(obs).float().to(device)
        
        # Get deterministic action
        with torch.no_grad():
            action = policy_network.get_deterministic_argmax_action(obs_tensor)
        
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