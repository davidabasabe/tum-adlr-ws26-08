import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.PPO import PPO_training_loop
from RL2.ValueNetwork import GRUValueNetwork
from RL2.PolicyNetwork import GRUPolicyNetwork
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from RL2.TaskFactory import TaskSpec, TaskFactory
import torch
import torch.nn as nn
import wandb
import numpy as np
import time
from pathlib import Path
import metaworld

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#######################################
##           ENV CREATION            ##
#######################################

# Sample MetaWorld ML1 pick-place task
ml1 = metaworld.ML1('pick-place-v3')

task_name = 'pick-place-v3'
env_cls = ml1.train_classes[task_name]

# Get all 50 training task variations (different goal positions)
train_tasks = [task for task in ml1.train_tasks]
test_tasks = [task for task in ml1.test_tasks]  # 10 held-out test variations

n_envs = 30

print(f"Task: {task_name}")
print(f"Number of training task variations: {len(train_tasks)}")
print(f"Number of test task variations: {len(test_tasks)}")

# Create TaskSpec for each training task variation
task_specs = []
for task in train_tasks:
    task_specs.append(
        TaskSpec(
            env_ctor=env_cls,
            kwargs={},  # No kwargs needed, task is set via set_task()
            task=task,  # MetaWorld task object with specific goal
            weight=1.0  # Equal probability for all task variations
        )
    )

# Create TaskFactory that will sample different goal positions
task_factory = TaskFactory(
    task_specs=task_specs,
    num_envs=n_envs,  # Vectorized copies of the same sampled task
)

# Sample one task to get observation/action space
envs = task_factory.sample()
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
mini_batch_size = 25 # Batches are done per n envs, so 5 means 5 parallel envs are processed at the same time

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
        project="metaworld-ppo-rnn-baseline",
        name=f"ppo-{task_name}",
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
            
            # PPO specific
            "clip_epsilon": clip_epsilon,
            "entropy_coeff": entropy_coeff,
            "gradient_max_norm": gradient_max_norm,
        },
        tags=["PPO", "MetaWorld", "Baseline", "pick-place"],
        notes=f"Baseline PPO training on single MetaWorld task: {task_name}"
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
    directory = Path(f"models/metaworld_baseline_{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    
    model_name = f'metaworld_{task_name}_ppo'
    policy_name = f'{model_name}_policy.pth'
    value_net_name = f'{model_name}_value_function.pth'
    
    torch.save(policy_network.state_dict(), directory / policy_name)
    torch.save(value_network.state_dict(), directory / value_net_name)
    print(f"\nModels saved to: {directory}")
    print("Training completed")

#######################################
##          EVALUATION LOOP          ##
#######################################

print("\n=== Starting Evaluation ===")
policy_network.eval()

# Create render environment for visualization
render_env = env_cls(render_mode="human")
render_env.set_task(selected_task)

eval_episodes = 5
episode_rewards = []
episode_successes = []

for episode in range(eval_episodes):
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
    
    episode_rewards.append(episode_reward)
    episode_successes.append(episode_success)
    print(f"Episode {episode + 1}/{eval_episodes} - Reward: {episode_reward:.2f}, Success: {episode_success}")

print(f"\n=== Evaluation Results ===")
print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
print(f"Min Reward: {np.min(episode_rewards):.2f}")
print(f"Max Reward: {np.max(episode_rewards):.2f}")
print(f"Success Rate: {np.mean(episode_successes):.2%}")

render_env.close()
single_env.close()