import os
import sys
import torch
# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import gymnasium as gym
from functools import partial
from RL2.TaskFactory import TaskSpec, TaskFactory
from RL2.ValueNetwork import GRUValueNetwork
from RL2.PolicyNetwork import GRUPolicyNetwork
from RL2.RL2 import RL2_training_loop, RL2_policy_input_creator
from RL2.utils import determine_action_number, determine_action_type
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import torch
import torch.nn as nn
import wandb
import numpy as np
import time
from pathlib import Path

# Use the raw class, not gym.make, so kwargs are explicit
from gymnasium.envs.box2d.lunar_lander import LunarLander

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


#######################################
##     HYPERPARAMETER DEFINITION     ##
#######################################

# GRU hyperparameters
hidden_size = 256
num_layers = 2

# Hyperparameters
gamma = 0.995 # Consider gamma impacts advantages in the long run
gae_lambda = 0.99 # Consider lambda impacts advantages in the long run
horizon = 500 # Consider horizon length impacts advantages in the long run
iterations = 75
clip_epsilon = 0.2
entropy_coeff = 0.02
gradient_max_norm = 0.5
trials = 40
episodes_per_trial = 5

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

n_envs = 100

# Evaluation Params
eval_episodes = 8
evaluate_inside_distribution = True

####################################################
##           ENV DISTRIBUTION CREATION            ##
####################################################

def lunar_ctor(**kwargs):
    return LunarLander(**kwargs)

task_specs = [
    # Baseline
    TaskSpec(
        env_ctor=lunar_ctor,
        kwargs=dict(
            continuous=True,
            gravity=-10.0,
            enable_wind=False,
        ),
        weight=1.0,
    ),

    # Mild wind
    TaskSpec(
        env_ctor=lunar_ctor,
        kwargs=dict(
            continuous=True,
            gravity=-10.0,
            enable_wind=True,
            wind_power=1.0,
            turbulence_power=1.0,
        ),
        weight=1.0,
    ),

    # Strong wind
    TaskSpec(
        env_ctor=lunar_ctor,
        kwargs=dict(
            continuous=True,
            gravity=-10.0,
            enable_wind=True,
            wind_power=2.0,
            turbulence_power=1.8,
        ),
        weight=1.0,
    ),

    # Low gravity (Moon++)
    TaskSpec(
        env_ctor=lunar_ctor,
        kwargs=dict(
            continuous=True,
            gravity=-5.0,
            enable_wind=False,
        ),
        weight=0.5,
    ),

    # High gravity + wind (hard mode)
    TaskSpec(
        env_ctor=lunar_ctor,
        kwargs=dict(
            continuous=True,
            gravity=-11.9,
            enable_wind=True,
            wind_power=4.0,
            turbulence_power=2.0,
        ),
        weight=0.5,
    ),
]

task_factory = TaskFactory(
    task_specs=task_specs,
    num_envs=n_envs,   # vectorized copies of the *same* sampled task
)

envs = task_factory.sample()
obs_space = envs.single_observation_space
act_space = envs.single_action_space

if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n + out_features + 2
else:
    in_features = obs_space.shape[0] + out_features + 2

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
        project="rl2-lunar-lander",
        name="rl2-run",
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
        tags=["RL2", "LunarLander", "Continuous", "Recurrent"], 
        notes="Recurrent RL2 training on continuous LunarLander with GRU networks" 
    )


# Before training
print("Initial policy params sample:")
for name, param in list(policy_network.named_parameters())[:2]:
    print(f"{name}: {param.data.flatten()[:5]}")

#######################################
##          TRAINING LOOP            ##
#######################################

try:
    RL2_training_loop(
        policy_network, value_network, task_factory, trials, episodes_per_trial, horizon, gamma,
        gae_lambda, num_epochs, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm, policy_optimizer_args,
        value_optimizer_args, device, use_wandb=use_wandb
    )
            
except KeyboardInterrupt:
    print("\nTraining interrupted by user")
finally:
    if use_wandb:
        wandb.finish()
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    directory = Path(f"models/rl2_{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    policy_name = 'policy.pth'
    value_net_name = 'value_function.pth'
    model_name = 'rl2'
    if model_name:
        policy_name = model_name + '_policy.pth'
        value_net_name = model_name + '_value_function.pth'
    torch.save(policy_network.state_dict(), f"models/rl2_{timestamp}/{policy_name}")
    torch.save(value_network.state_dict(), f"models/rl2_{timestamp}/{value_net_name}")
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

# Number of trials and episodes per trial for evaluation
eval_trials = 3
eval_episodes_per_trial = 5

all_trial_rewards = []

for trial in range(eval_trials):
    print(f"\n{'='*50}")
    print(f"EVALUATION TRIAL {trial + 1}/{eval_trials}")
    
    # Sample a task from the task factory (or create a specific one)
    if evaluate_inside_distribution:
        # Sample from training distribution
        print("Testing on IN-DISTRIBUTION task")
        render_env = gym.make(
            "LunarLander-v3",
            render_mode="human",
            continuous=True,
            gravity=-10.0,
            enable_wind=True,
            wind_power=2.0,
            turbulence_power=1.8,
        )
    else:
        # Out-of-distribution task
        print("Testing on OUT-OF-DISTRIBUTION task")
        render_env = gym.make(
            "LunarLander-v3",
            render_mode="human",
            continuous=True,
            gravity=-2.0,          # unseen gravity
            enable_wind=True,
            wind_power=6.0,        # stronger wind
            turbulence_power=10.0,  # stronger turbulence
        )
    
    num_actions = determine_action_number(render_env)
    action_type = determine_action_type(render_env)
    
    # ✅ Reset hidden state at the START of each trial (NOT between episodes)
    policy_network.reset_hidden_state(batch_size=1, device=device)
    
    trial_episode_rewards = []
    
    # Initialize previous action/reward/done for first step of first episode
    if isinstance(render_env.action_space, gym.spaces.Discrete):
        prev_actions = torch.zeros(1, num_actions).to(device)
    else:  # continuous
        prev_actions = torch.zeros(1, num_actions).to(device)
    prev_rewards = torch.zeros(1, 1).to(device)
    prev_dones = torch.ones(1, 1).to(device)  # episode start signal
    
    for episode in range(eval_episodes_per_trial):
        obs, _ = render_env.reset()
        episode_reward = 0
        done = False
    
        # Convert obs to tensor
        obs = torch.from_numpy(obs).float().to(device)
        
        # At episode start (after reset), set prev_dones to 1.0 to signal new episode
        prev_dones = torch.ones(1, 1).to(device)
        
        while not done:
            # Construct RL² network input (obs + prev_action + prev_reward + prev_done)
            network_input = RL2_policy_input_creator(
                obs, prev_actions, prev_rewards, prev_dones, 
                action_type, num_actions, device=device
            )
            
            # Get deterministic action
            with torch.no_grad():
                action = policy_network.get_deterministic_argmax_action(network_input)
            
            # Step the environment
            next_obs, reward, terminated, truncated, info = render_env.step(action)
            episode_reward += reward
            done = terminated or truncated
    
            # Update obs for next iteration
            obs = torch.from_numpy(next_obs).float().to(device)
            
            # Convert action to tensor for next network input
            if action_type == "continuous":
                prev_actions = torch.from_numpy(action).float().unsqueeze(0).to(device)
            else:
                prev_actions = torch.zeros(1, num_actions).to(device)
                prev_actions[0, action] = 1.0
            
            prev_rewards = torch.tensor([[reward]], dtype=torch.float32).to(device)
            prev_dones = torch.tensor([[float(done)]], dtype=torch.float32).to(device)
            
            render_env.render()
        
        trial_episode_rewards.append(episode_reward)
        print(f"  Episode {episode + 1}/{eval_episodes_per_trial} - Reward: {episode_reward:.2f}")
    
    # Trial statistics
    trial_mean = np.mean(trial_episode_rewards)
    trial_std = np.std(trial_episode_rewards)
    all_trial_rewards.append(trial_episode_rewards)
    
    print(f"\nTrial {trial + 1} Summary:")
    print(f"  Mean Reward: {trial_mean:.2f} ± {trial_std:.2f}")
    print(f"  Adaptation: First episode = {trial_episode_rewards[0]:.2f}, Last episode = {trial_episode_rewards[-1]:.2f}")
    
    render_env.close()

# Overall evaluation statistics
print(f"\n{'='*50}")
print(f"=== OVERALL EVALUATION RESULTS ===")
print(f"{'='*50}")

all_rewards = [r for trial in all_trial_rewards for r in trial]
trial_means = [np.mean(trial) for trial in all_trial_rewards]

print(f"\nAcross all {eval_trials} trials:")
print(f"  Overall Mean Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
print(f"  Overall Min Reward: {np.min(all_rewards):.2f}")
print(f"  Overall Max Reward: {np.max(all_rewards):.2f}")

print(f"\nPer-trial statistics:")
print(f"  Mean of trial means: {np.mean(trial_means):.2f} ± {np.std(trial_means):.2f}")
print(f"  Best trial mean: {np.max(trial_means):.2f}")
print(f"  Worst trial mean: {np.min(trial_means):.2f}")

# Adaptation analysis
first_episodes = [trial[0] for trial in all_trial_rewards]
last_episodes = [trial[-1] for trial in all_trial_rewards]

print(f"\nAdaptation Analysis:")
print(f"  First episodes mean: {np.mean(first_episodes):.2f} ± {np.std(first_episodes):.2f}")
print(f"  Last episodes mean: {np.mean(last_episodes):.2f} ± {np.std(last_episodes):.2f}")
print(f"  Average improvement: {np.mean(last_episodes) - np.mean(first_episodes):.2f}")