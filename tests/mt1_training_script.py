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
import metaworld
import random

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#######################################
##           ENV CREATION            ##
#######################################

# Use MT1 for domain randomization with multiple task variations
mt1 = metaworld.MT1('pick-place-v3')  

# Get the task and environment class
task_name = 'pick-place-v3'
env_cls = mt1.train_classes[task_name]
train_tasks = [task for task in mt1.train_tasks]

print(f"Training on task: {task_name}")
print(f"Number of task variations available: {len(train_tasks)}")

# Create vectorized environments with domain randomization
n_envs = 50

def make_env():
    """Factory function to create a MetaWorld environment with randomized task"""
    env = env_cls()
    # Randomly sample a task variation for domain randomization
    task = random.choice(train_tasks)
    env.set_task(task)
    return env

# Create vectorized environments (each will have a different task variation)
envs = AsyncVectorEnv([make_env for _ in range(n_envs)])

# Get observation and action space dimensions
single_env = env_cls()
single_env.set_task(train_tasks[0])
obs_space = single_env.observation_space
act_space = single_env.action_space

if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n
else:
    in_features = obs_space.shape[0]

if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

print(f"Observation dim: {in_features}")
print(f"Action dim: {out_features}")

#######################################
##     HYPERPARAMETER DEFINITION     ##
#######################################

# GRU hyperparameters
hidden_size = 256
num_layers = 2

val_hidden_size= 256
val_num_layers = 2

# Hyperparameters
gamma = 0.995
gae_lambda = 0.95 # Think of long term reward assignment
horizon = 500  # MetaWorld episodes are typically 500 steps
iterations = 400
clip_epsilon = 0.2
entropy_coeff = 0.005
gradient_max_norm = 0.5
tbptt_chunk_size = 600

# Optimizer arguments
policy_optimizer_args = {
    "lr": 5e-4,
    "weight_decay": 0.0,
    "betas": (0.9, 0.999)
}

value_optimizer_args = {
    "lr": 5e-4,
    "weight_decay": 0.0,
    "betas": (0.9, 0.999)
}

num_epochs = 10
mini_batch_size = 25 # Batches are done per n envs, so 25 means 25 parallel envs are processed at the same time

#######################################
##         NETWORK CREATION          ##
#######################################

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

# Create GRU module for value network
value_gru = nn.GRU(
    input_size=in_features,
    hidden_size=val_hidden_size,
    num_layers=val_num_layers,
    batch_first=True
)

# Create GRU-based value network
value_network = GRUValueNetwork(gru_net=value_gru)
print("GRU Value Network initialized")

#######################################
##         W&B CONFIGURATION         ##
#######################################

use_wandb = True
if use_wandb:
    wandb.init(
        project="metaworld-ppo-rnn-mt1",
        name=f"ppo-mt1-{task_name}",
        config={
            # Training hyperparameters
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "horizon": horizon,
            "iterations": iterations,
            "n_envs": n_envs,
            "num_task_variations": len(train_tasks),
            
            # Optimizer parameters
            "learning_rate": policy_optimizer_args["lr"],
            "mini_batch_size": mini_batch_size,
            "optimization_epochs": num_epochs,
            
            # Policy Network architecture
            "policy_hidden_size": hidden_size,
            "policy_num_layers": num_layers,
            "policy_network_type": "GRU",

            # Value Network architecture
            "value_hidden_size": val_hidden_size,
            "value_num_layers": val_num_layers,
            "value_network_type": "GRU",
            
            # Environment
            "env_name": task_name,
            "training_mode": "MT1-DomainRandomization",
            
            # PPO specific
            "clip_epsilon": clip_epsilon,
            "entropy_coeff": entropy_coeff,
            "gradient_max_norm": gradient_max_norm,
        },
        tags=["PPO", "MetaWorld", "MT1", "DomainRandomization", "pick-place"],
        notes=f"MT1 PPO training with domain randomization on {task_name} ({len(train_tasks)} task variations)"
    )

#######################################
#  NETWORK INPUT CREATOR DEFINITION   #
#######################################

def simple_network_input_creator(obs, prev_actions, prev_rewards, prev_dones, 
                                  action_type, num_actions, device=None):
    """
    For standard recurrent PPO, we just return the observation.
    The GRU's hidden state handles temporal dependencies.
    """
    return obs

#######################################
##          TRAINING LOOP            ##
#######################################

print("\n=== Starting Training ===")
print(f"Task: {task_name}")
print(f"Training mode: MT1 (Domain Randomization)")
print(f"Number of task variations: {len(train_tasks)}")
print(f"Number of environments: {n_envs}")
print(f"Horizon: {horizon}")
print(f"Total iterations: {iterations}")
print("=" * 50)

try:
    PPO_training_loop(
        env=envs,
        policy=policy_network,
        value_network=value_network,
        networks_are_recurrent=True,
        horizon=horizon,
        clip_epsilon=clip_epsilon,
        num_epochs=num_epochs,
        mini_batch_size=mini_batch_size,
        entropy_coeff=entropy_coeff,
        gradient_max_norm=gradient_max_norm,
        gamma=gamma,
        gae_lambda=gae_lambda,
        tbptt_chunk_size=tbptt_chunk_size,
        network_input_creator=simple_network_input_creator,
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
    
    # Save models
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    directory = Path(f"models/metaworld_mt1_{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    
    model_name = f'metaworld_mt1_{task_name}_ppo'
    policy_name = f'{model_name}_policy.pth'
    value_net_name = f'{model_name}_value_function.pth'
    
    torch.save(policy_network.state_dict(), directory / policy_name)
    torch.save(value_network.state_dict(), directory / value_net_name)
    print(f"\nModels saved to: {directory}")
    print("Training completed")

single_env.close()

#######################################
##          EVALUATION LOOP          ##
#######################################

print("\n=== Starting Evaluation ===")
print("Evaluating on multiple task variations...")
policy_network.eval()

eval_episodes_per_task = 3
num_tasks_to_eval = min(5, len(train_tasks))  # Evaluate on up to 5 different task variations

all_rewards = []
all_successes = []

for task_idx in range(num_tasks_to_eval):
    task = train_tasks[task_idx]
    print(f"\nEvaluating on task variation {task_idx + 1}/{num_tasks_to_eval}")
    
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
    
    print(f"Task {task_idx + 1} - Mean Reward: {np.mean(task_rewards):.2f}, Success Rate: {np.mean(task_successes):.2%}")
    render_env.close()

print(f"\n=== Overall Evaluation Results (across {num_tasks_to_eval} task variations) ===")
print(f"Mean Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
print(f"Min Reward: {np.min(all_rewards):.2f}")
print(f"Max Reward: {np.max(all_rewards):.2f}")
print(f"Success Rate: {np.mean(all_successes):.2%}")