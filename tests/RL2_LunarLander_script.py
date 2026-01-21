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
horizon = 1000 # Consider horizon length impacts advantages in the long run
iterations = 75
clip_epsilon = 0.2
entropy_coeff = 0.02
gradient_max_norm = 0.5
trials = 20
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
eval_episodes = 5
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
            turbulence_power=5.0,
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
            gravity=-12.0,
            enable_wind=True,
            wind_power=4.0,
            turbulence_power=3.0,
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
        value_optimizer_args, device
    )
            
except KeyboardInterrupt:
    print("\nTraining interrupted by user")
finally:
    if use_wandb:
        wandb.finish()
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    directory = Path(f"models/gru_{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    policy_name = 'policy.pth'
    value_net_name = 'value_function.pth'
    model_name = 'recurrent_ppo_gru'
    if model_name:
        policy_name = model_name + '_policy.pth'
        value_net_name = model_name + '_value_function.pth'
    torch.save(policy_network.state_dict(), f"models/gru_{timestamp}/{policy_name}")
    torch.save(value_network.state_dict(), f"models/gru_{timestamp}/{value_net_name}")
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
if evaluate_inside_distribution:
    # match training task distribution (pick a representative setting)
    render_env = gym.make(
        "LunarLander-v3",
        render_mode="human",
        continuous=True,
        gravity=-8.0,
        enable_wind=True,
        wind_power=2.0,
        turbulence_power=1.0,
    )
else:
    # out-of-distribution task
    render_env = gym.make(
        "LunarLander-v3",
        render_mode="human",
        continuous=True,
        gravity=-2.0,          # unseen gravity
        enable_wind=True,
        wind_power=6.0,        # stronger wind
        turbulence_power=10.0,  # stronger turbulence
    )

act_space = render_env.single_action_space
num_actions = determine_action_number(render_env)
action_type = determine_action_type(render_env)

episode_rewards = []

# ✅ Reset hidden state at the start of a trial, keep it throughout episodes
policy_network.reset_hidden_state(batch_size=1, device=device)
prev_network_input = None

for episode in range(eval_episodes):
    obs, _ = render_env.reset()
    episode_reward = 0
    done = False

    # Convert obs to tensor
    obs = torch.from_numpy(obs).float().to(device)
    
    while not done:

        if (prev_network_input is None):
            # Previous action
            if isinstance(render_env.action_space, gym.spaces.Discrete):
                # One-hot vector of length n for each environment
                prev_actions = torch.zeros(1, act_space.n)
            else:  # continuous
                act_dim = num_actions
                prev_actions = torch.zeros(1, act_space.shape[0])
            # Previous reward
            prev_rewards = torch.zeros(1, 1)
            # Previous done
            prev_dones = torch.ones(1, 1)  # episode start signal

            network_input = RL2_policy_input_creator(obs, prev_actions, prev_rewards, prev_dones, action_type, num_actions, device=device)
        else:
            network_input = prev_network_input
        
        # Get deterministic action
        with torch.no_grad():
            action = policy_network.get_deterministic_argmax_action(network_input)
        
        next_obs, reward, terminated, truncated, info = render_env.step(action)
        episode_reward += reward
        done = terminated | truncated

        # Construct network input for next iteration
        network_input = RL2_policy_input_creator(next_obs, action, reward, done, action_type, num_actions, device=device)
        

        #if not done:
        #    obs = next_obs
        
        render_env.render()
    
    episode_rewards.append(episode_reward)
    print(f"Episode {episode + 1}/{eval_episodes} - Reward: {episode_reward:.2f}")

print(f"\n=== Evaluation Results ===")
print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
print(f"Min Reward: {np.min(episode_rewards):.2f}")
print(f"Max Reward: {np.max(episode_rewards):.2f}")

render_env.close()