import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.ValueNetwork import FeedForwardValueNetwork
from RL2.PolicyNetwork import FeedForwardPolicyNetwork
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

horizon = 500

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

# Hyperparameters (must match training!)
num_hidden = 256

# Create policy network
policy_hidden_one = nn.Linear(in_features, num_hidden)
policy_relu = nn.ReLU()
policy_dropout_one = nn.Dropout(p=0.5)
policy_hidden_two = nn.Linear(num_hidden, num_hidden)
policy_relu_two = nn.ReLU()
policy_dropout_two = nn.Dropout(p=0.5)
policy_hidden_layers = [policy_hidden_one, policy_relu, policy_dropout_one, policy_hidden_two, policy_relu_two, policy_dropout_two]
policy_hidden_network = nn.Sequential(*policy_hidden_layers)

# Create FeedForward policy network
policy_network = FeedForwardPolicyNetwork(
    action_space=act_space,
    hidden_net=policy_hidden_network,
)

print("FeedForward Policy Network initialized")

#######################################
#  NETWORK INPUT CREATOR DEFINITION   #
#######################################

def simple_network_input_creator(obs, prev_actions, prev_rewards, prev_dones, 
                                  action_type, num_actions, device=None):
    """
    Simple input creator, passes just raw obs forward
    """
    return obs

#######################################
##          LOAD TRAINED MODEL       ##
#######################################

# Update this path to your trained model
model_path = "models/PPO_FF_MC_Lunar_Lander_Dropout_Solved/new_ppo_structure_test_policy.pth"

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
    
    for timestep in range(horizon):
        # Convert obs to tensor
        obs_tensor = torch.from_numpy(obs).float().to(device)
        
        # Get deterministic action
        with torch.no_grad():
            action = policy_network.get_deterministic_argmax_action(obs)
        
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