import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.ValueNetwork import GRUValueNetwork
from RL2.PolicyNetwork import GRUPolicyNetwork, EncoderGRUPolicyNetwork
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import metaworld
import random

#######################################
##         DEVICE & ENV SETUP        ##
#######################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create MetaWorld MT1 environment
mt1 = metaworld.MT1('pick-place-v3')

task_name = 'pick-place-v3'
env_cls = mt1.train_classes[task_name]
all_tasks = [task for task in mt1.train_tasks]

NUM_TEST_TASKS = 10  # Hold out at least 10 tasks for testing

# Shuffle once with a fixed seed for reproducibility
rng = random.Random(42)
shuffled_tasks = all_tasks.copy()
rng.shuffle(shuffled_tasks)

test_tasks  = shuffled_tasks[:NUM_TEST_TASKS]   # Never seen during training
train_tasks = shuffled_tasks[NUM_TEST_TASKS:]   # Used only for training

print(f"Task: {task_name}")
print(f"Number of training task variations: {len(train_tasks)}")

# Get observation and action space dimensions
single_env = env_cls()
single_env.set_task(test_tasks[0])
obs_space = single_env.observation_space
act_space = single_env.action_space

# Get dimensions
if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n
else:
    in_features = obs_space.shape[0]

print(f"Observation dim: {in_features}")
print(f"Action dim: {out_features}")

#######################################
##         NETWORK CREATION          ##
#######################################

# For original MT1 policy (trained on all task variations)

## GRU hyperparameters (must match training!)
#hidden_size = 256
#num_layers = 2
#
## Create GRU module for policy
#policy_gru = nn.GRU(
#    input_size=in_features,
#    hidden_size=hidden_size,
#    num_layers=num_layers,
#    batch_first=True
#)
#
## Create GRU-based policy network
#policy_network = GRUPolicyNetwork(
#    action_space=act_space,
#    gru_net=policy_gru,
#)
#
#print("GRU Policy Network initialized")


# For new MT1 policy (trained on less variations, test set separated from training tasks)

hidden_sie = 256
num_layers = 2

policy_encoder = nn.Sequential(
    nn.Linear(in_features, 256), 
    nn.ReLU(),
    nn.Linear(256, 256),
    nn.ReLU()
)

policy_gru = nn.GRU(
    input_size=256,
    hidden_size=hidden_sie,
    num_layers=num_layers,
    batch_first=True
)

policy_network = EncoderGRUPolicyNetwork(
    action_space=env_cls().action_space,
    gru_net=policy_gru,
    encoder=policy_encoder,
    obs_dim=in_features,
    use_layer_norm=False
)

print("GRU Policy Network initialized")

#######################################
##          LOAD TRAINED MODEL       ##
#######################################

# Update this path to your trained model
model_path = "models/metaworld_mt1_id_vs_ood_model/metaworld_mt1_pick-place-v3_ppo_policy.pth"

# Load the trained weights
policy_network.load_state_dict(torch.load(model_path, map_location=device))
policy_network.to(device)
policy_network.eval()

print(f"Loaded model from: {model_path}")

#######################################
##          EVALUATION LOOP          ##
#######################################

print("\n=== Starting Evaluation on Multiple Task Variations ===")

eval_episodes_per_task = 1
num_tasks_to_eval = min(10, len(test_tasks))  # Evaluate on up to 10 different task variations
horizon = 200

all_rewards = []
all_successes = []

try:
    for task_idx in range(num_tasks_to_eval):
        task = test_tasks[task_idx]
        print(f"\n{'='*50}")
        print(f"Evaluating on task variation {task_idx + 1}/{num_tasks_to_eval}")
        
        # Create render environment for this specific task
        render_env = env_cls(render_mode="human")
        render_env.set_task(task)
        
        task_rewards = []
        task_successes = []
        
        for episode in range(eval_episodes_per_task):
            obs, _ = render_env.reset()
            episode_reward = 0
            episode_success = False
            done = False
            
            # Reset hidden state at the start of each episode
            policy_network.reset_hidden_state(batch_size=1, device=device)
            
            step_count = 0
            while not done and step_count < horizon:
                # Convert obs to tensor
                obs_tensor = torch.from_numpy(obs).float().to(device)
                
                # Get deterministic action
                with torch.no_grad():
                    action = policy_network.get_deterministic_argmax_action(obs_tensor)
                
                next_obs, reward, terminated, truncated, info = render_env.step(action)
                episode_reward += reward
                
                # MetaWorld provides success signal in info
                if 'success' in info:
                    episode_success = episode_success or info['success']
                
                done = terminated or truncated
                step_count += 1
                
                if not done:
                    obs = next_obs

                render_env.render()
            
            task_rewards.append(episode_reward)
            task_successes.append(episode_success)
            print(f"  Episode {episode + 1}/{eval_episodes_per_task} - Reward: {episode_reward:.2f}, Success: {episode_success}, Steps: {step_count}")
        
        all_rewards.extend(task_rewards)
        all_successes.extend(task_successes)
        
        print(f"\nTask {task_idx + 1} Summary:")
        print(f"  Mean Reward: {np.mean(task_rewards):.2f} ± {np.std(task_rewards):.2f}")
        print(f"  Success Rate: {np.mean(task_successes):.2%} ({sum(task_successes)}/{eval_episodes_per_task})")
        
        render_env.close()

    print(f"\n{'='*50}")
    print(f"=== Overall Evaluation Results (across {num_tasks_to_eval} task variations) ===")
    print(f"{'='*50}")
    print(f"Mean Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Min Reward: {np.min(all_rewards):.2f}")
    print(f"Max Reward: {np.max(all_rewards):.2f}")
    print(f"Success Rate: {np.mean(all_successes):.2%} ({sum(all_successes)}/{len(all_successes)})")

except KeyboardInterrupt:
    print("\nEvaluation interrupted by user")
finally:
    if 'render_env' in locals():
        render_env.close()
    single_env.close()