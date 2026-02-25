import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.TaskFactory import TaskSpec, TaskFactory
from RL2.ValueNetwork import GRUValueNetwork
from RL2.PolicyNetwork import GRUPolicyNetwork
from RL2.RL2 import RL2_policy_input_creator
from RL2.utils import determine_action_number, determine_action_type
from gymnasium.envs.box2d.lunar_lander import LunarLander
import torch
import torch.nn as nn
import numpy as np

#######################################
##         DEVICE & ENV SETUP        ##
#######################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

#######################################
##      EVALUATION CONFIGURATION     ##
#######################################

# Set to True to test on training distribution, False for out-of-distribution
evaluate_inside_distribution = False

# Number of trials
num_trials = 5
episodes_per_trial = 5
horizon = 1000

# Out-of-distribution task configuration (only used if evaluate_inside_distribution = False)
ood_task_config = {
    "gravity": -2.0,          # unseen gravity
    "enable_wind": True,
    "wind_power": 2.0,        # stronger wind
    "turbulence_power": 3.0, # stronger turbulence
}

####################################################
##           ENV DISTRIBUTION CREATION            ##
####################################################

def lunar_ctor(**kwargs):
    return LunarLander(**kwargs)

# Same task specs as in training
task_specs = [
    # Baseline
    TaskSpec(
        env_ctor=lunar_ctor,
        kwargs=dict(
            continuous=True,
            gravity=-10.0,
            enable_wind=False,
            render_mode="human"  # Add render mode for visualization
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
            render_mode="human"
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
            render_mode="human"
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
            render_mode="human"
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
            render_mode="human"
        ),
        weight=0.5,
    ),
]

if not evaluate_inside_distribution:
    # Out-of-distribution: use the specified OOD task configuration
    print("\n=== Testing on OUT-OF-DISTRIBUTION task ===")
    print(f"OOD Configuration:")
    print(f"  Gravity: {ood_task_config['gravity']}")
    print(f"  Wind enabled: {ood_task_config['enable_wind']}")
    print(f"  Wind power: {ood_task_config['wind_power']}")
    print(f"  Turbulence power: {ood_task_config['turbulence_power']}")
    
    task_specs = [
        TaskSpec(
            env_ctor=lunar_ctor,
            kwargs=dict(
                continuous=True,
                gravity=ood_task_config['gravity'],
                enable_wind=ood_task_config['enable_wind'],
                wind_power=ood_task_config['wind_power'],
                turbulence_power=ood_task_config['turbulence_power'],
                render_mode="human"
            ),
            weight=1.0,
        )
    ]
else:
    print("\n=== Testing on IN-DISTRIBUTION tasks ===")

# Create task factory (num_envs=1 for single environment evaluation)
task_factory = TaskFactory(
    task_specs=task_specs,
    num_envs=1,  # Single environment for evaluation
)

# Get observation and action space from a sample environment
sample_env = task_factory.sample()
obs_space = sample_env.single_observation_space if hasattr(sample_env, 'single_observation_space') else sample_env.observation_space
act_space = sample_env.single_action_space if hasattr(sample_env, 'single_action_space') else sample_env.action_space
sample_env.close()

# Get dimensions for RL² input (obs + action + reward + done)
if isinstance(obs_space, gym.spaces.Discrete):
    obs_dim = obs_space.n
else:
    obs_dim = obs_space.shape[0]

if isinstance(act_space, gym.spaces.Discrete):  
    act_dim = act_space.n
else: 
    act_dim = act_space.shape[0]

# RL² input = observation + previous action + previous reward + previous done
in_features = obs_dim + act_dim + 2

num_actions = act_dim if isinstance(act_space, gym.spaces.Box) else act_space.n
action_type = "continuous" if isinstance(act_space, gym.spaces.Box) else "discrete"

print(f"Action type: {action_type}")
print(f"Number of actions: {num_actions}")
print(f"RL² input features: {in_features}")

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
    batch_first=True,
)

# Create GRU-based policy network
policy_network = GRUPolicyNetwork(
    action_space=act_space,
    gru_net=policy_gru,
    use_layer_norm=False,
)

print("GRU Policy Network initialized")

#######################################
##          LOAD TRAINED MODEL       ##
#######################################

# Update this path to your trained RL² model
model_path = "models/rl2_lunar_lander/rl2_policy.pth"

# Load the trained weights
policy_network.load_state_dict(torch.load(model_path, map_location=device))
policy_network.to(device)
policy_network.eval()

print(f"Loaded RL² model from: {model_path}")

#######################################
##          EVALUATION LOOP          ##
#######################################

print(f"\n=== Starting RL² Evaluation ===")
print(f"Trials: {num_trials}, Episodes per trial: {episodes_per_trial}\n")

all_trial_rewards = []
all_trial_configs = []

for trial in range(num_trials):
    print(f"\n{'='*50}")
    print(f"TRIAL {trial + 1}/{num_trials}")
    
    # Sample a new task from the task factory at the start of each trial
    render_env = task_factory.sample()
    
    # Extract environment configuration for logging
    if hasattr(render_env, 'envs'):
        # It's a VectorEnv, get the first env
        actual_env = render_env.envs[0].unwrapped
    else:
        actual_env = render_env.unwrapped
    
    trial_config = {
        "gravity": actual_env.gravity,
        "enable_wind": actual_env.enable_wind,
        "wind_power": actual_env.wind_power if actual_env.enable_wind else 0.0,
        "turbulence_power": actual_env.turbulence_power if actual_env.enable_wind else 0.0,
    }
    all_trial_configs.append(trial_config)
    
    print(f"Task Configuration:")
    print(f"  Gravity: {trial_config['gravity']}")
    print(f"  Wind enabled: {trial_config['enable_wind']}")
    if trial_config['enable_wind']:
        print(f"  Wind power: {trial_config['wind_power']}")
        print(f"  Turbulence power: {trial_config['turbulence_power']}")
    print(f"{'='*50}")
    
    # ✅ Reset hidden state at the START of each trial (NOT between episodes)
    # This is crucial for RL² - the policy adapts across episodes within a trial
    policy_network.reset_hidden_state(batch_size=1, device=device)
    
    trial_episode_rewards = []
    
    # Initialize previous action/reward/done for first step of first episode
    if isinstance(act_space, gym.spaces.Discrete):
        prev_actions = torch.zeros(1, num_actions).to(device)
    else:  # continuous
        prev_actions = torch.zeros(1, num_actions).to(device)
    prev_rewards = torch.zeros(1, 1).to(device)
    prev_dones = torch.ones(1, 1).to(device)  # episode start signal
    
    for episode in range(episodes_per_trial):
        obs, _ = render_env.reset()
        episode_reward = 0
        done = False
        
        # Convert obs to tensor
        obs = torch.from_numpy(obs).float().to(device)
        
        # At episode start (after reset), set prev_dones to 1.0
        prev_dones = torch.ones(1, 1).to(device)
        
        for timestep in range(horizon):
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
        print(f"  Episode {episode + 1}/{episodes_per_trial} - Reward: {episode_reward:.2f}")
    
    # Trial statistics
    trial_mean = np.mean(trial_episode_rewards)
    trial_std = np.std(trial_episode_rewards)
    all_trial_rewards.append(trial_episode_rewards)
    
    print(f"\nTrial {trial + 1} Summary:")
    print(f"  Mean Reward: {trial_mean:.2f} ± {trial_std:.2f}")
    print(f"  Episode Rewards: {[f'{r:.2f}' for r in trial_episode_rewards]}")
    print(f"  Adaptation: First episode = {trial_episode_rewards[0]:.2f}, Last episode = {trial_episode_rewards[-1]:.2f}")
    
    render_env.close()

#######################################
##          FINAL STATISTICS         ##
#######################################

print(f"\n{'='*50}")
print(f"=== OVERALL EVALUATION RESULTS ===")
print(f"{'='*50}")

# Flatten all rewards
all_rewards = [r for trial in all_trial_rewards for r in trial]

# Calculate per-trial metrics
trial_means = [np.mean(trial) for trial in all_trial_rewards]
trial_stds = [np.std(trial) for trial in all_trial_rewards]

print(f"\nAcross all {num_trials} trials:")
print(f"  Overall Mean Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
print(f"  Overall Min Reward: {np.min(all_rewards):.2f}")
print(f"  Overall Max Reward: {np.max(all_rewards):.2f}")

print(f"\nPer-trial statistics:")
print(f"  Mean of trial means: {np.mean(trial_means):.2f} ± {np.std(trial_means):.2f}")
print(f"  Best trial mean: {np.max(trial_means):.2f}")
print(f"  Worst trial mean: {np.min(trial_means):.2f}")

# Adaptation analysis (compare first vs last episode across trials)
first_episodes = [trial[0] for trial in all_trial_rewards]
last_episodes = [trial[-1] for trial in all_trial_rewards]

print(f"\nAdaptation Analysis:")
print(f"  First episodes mean: {np.mean(first_episodes):.2f} ± {np.std(first_episodes):.2f}")
print(f"  Last episodes mean: {np.mean(last_episodes):.2f} ± {np.std(last_episodes):.2f}")
print(f"  Average improvement: {np.mean(last_episodes) - np.mean(first_episodes):.2f}")

# Print task configurations tested
print(f"\nTask Configurations Tested:")
for i, config in enumerate(all_trial_configs):
    print(f"  Trial {i+1}: gravity={config['gravity']:.1f}, wind={config['enable_wind']}, " +
          f"wind_power={config['wind_power']:.1f}, turbulence={config['turbulence_power']:.1f}")

print("\nEvaluation complete!")