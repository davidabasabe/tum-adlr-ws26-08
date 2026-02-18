import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.TaskFactory import TaskSpec, TaskFactory
from RL2.ValueNetwork import EncoderGRUValueNetwork
from RL2.PolicyNetwork import EncoderGRUPolicyNetwork
from RL2.RL2 import RL2_training_loop, RL2_policy_input_creator
from RL2.utils import determine_action_number, determine_action_type
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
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
##     HYPERPARAMETER DEFINITION     ##
#######################################

# GRU hyperparameters
hidden_size = 256
num_layers = 2

# RL² hyperparameters
gamma = 0.99
gae_lambda = 0.95
horizon = 500  # MetaWorld episodes are typically 500 steps
iterations = 250
clip_epsilon = 0.2
entropy_coeff = 0.005
gradient_max_norm = 0.5
trials = 500  # Number of different tasks to sample
episodes_per_trial = 10  # Episodes per task (adaptation opportunity)
tbptt_chunk_size = 100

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
mini_batch_size = 10

n_envs = 50  # Parallel environments per task

# Evaluation Params
eval_trials = 3
eval_episodes_per_trial = 7
evaluate_inside_distribution = False  # Set to False to test on held-out test tasks

####################################################
##           ENV DISTRIBUTION CREATION            ##
####################################################

# Sample MetaWorld ML10
ml10 = metaworld.ML10()

# Collect all training tasks from all 10 task types
train_tasks = []
test_tasks = []
env_classes = {}

for task_name, env_cls in ml10.train_classes.items():
    tasks = [task for task in ml10.train_tasks if task.env_name == task_name]
    train_tasks.extend(tasks)
    for task in tasks:
        env_classes[task] = env_cls

for task_name, env_cls in ml10.test_classes.items():
    tasks = [task for task in ml10.test_tasks if task.env_name == task_name]
    test_tasks.extend(tasks)
    for task in tasks:
        env_classes[task] = env_cls

print(f"Task: ML10")
print(f"Number of training task variations: {len(train_tasks)}")
print(f"Number of test task variations: {len(test_tasks)}")

# Create TaskSpec for each training task variation
task_specs = []
for task in train_tasks:
    task_specs.append(
        TaskSpec(
            env_ctor=env_classes[task],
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

if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

# RL² network input: obs + prev_action + prev_reward + prev_done
if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n# + out_features + 2
else:
    in_features = obs_space.shape[0]# + out_features + 2

print(f"Observation dim: {obs_space.shape[0]}")
print(f"Action dim: {out_features}")
print(f"RL² network input dim: {in_features} (obs + prev_action + prev_reward + prev_done)")

#######################################
##         NETWORK CREATION          ##
#######################################

meta_inputs_dims = out_features + 2

# Create encoders for policy and value networks
policy_encoder = nn.Sequential(
    nn.Linear(in_features, 256), 
    nn.ReLU(),
    nn.Linear(256, 250),
    nn.ReLU()
    ) 

value_net_encoder = nn.Sequential(
    nn.Linear(in_features, 256), 
    nn.ReLU(),
    nn.Linear(256, 250),
    nn.ReLU()
    ) 

# Create GRU module for policy
policy_gru = nn.GRU(
    input_size= 250 + meta_inputs_dims,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

# Create GRU-based policy network
policy_network = EncoderGRUPolicyNetwork(
    action_space=act_space,
    gru_net=policy_gru,
    encoder=policy_encoder,
    obs_dim=in_features,
    use_layer_norm=False
)
print("GRU Policy Network initialized")

# Create GRU module for value network
value_gru = nn.GRU(
    input_size= 250 + meta_inputs_dims,
    hidden_size=hidden_size,
    num_layers=num_layers,
    batch_first=True
)

# Create GRU-based value network
value_network = EncoderGRUValueNetwork(
    gru_net=value_gru,
    encoder=value_net_encoder,
    obs_dim=in_features,
    use_layer_norm=False)

print("GRU Value Network initialized")

#######################################
##         W&B CONFIGURATION         ##
#######################################

use_wandb = True
if use_wandb:
    wandb.init(
        project="metaworld-rl2",
        name=f"rl2-ml10_mc",
        config={
            # Training hyperparameters
            "gamma": gamma,
            "gae_lambda": gae_lambda,
            "horizon": horizon,
            "iterations": iterations,
            "n_envs": n_envs,
            "trials": trials,
            "episodes_per_trial": episodes_per_trial,
            
            # Optimizer parameters
            "learning_rate": policy_optimizer_args["lr"],
            "mini_batch_size": mini_batch_size,
            "optimization_epochs": num_epochs,
            
            # Network architecture
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "network_type": "GRU",
            
            # Environment
            "env_name": "ML10",
            "num_task_variations": len(train_tasks),
            
            # PPO specific
            "clip_epsilon": clip_epsilon,
            "entropy_coeff": entropy_coeff,
            "gradient_max_norm": gradient_max_norm,
        },
        tags=["RL2", "MetaWorld", "ML10", "Meta-Learning"],
        notes=f"RL² meta-learning on {len(train_tasks)} variations of ML10"
    )

print("\nInitial policy params sample:")
for name, param in list(policy_network.named_parameters())[:2]:
    print(f"{name}: {param.data.flatten()[:5]}")

#######################################
##          TRAINING LOOP            ##
#######################################

print("\n=== Starting RL² Training ===")
print(f"Task: ML10")
print(f"Task variations: {len(train_tasks)}")
print(f"Trials per iteration: {trials}")
print(f"Episodes per trial: {episodes_per_trial}")
print(f"Horizon per episode: {horizon}")
print(f"Number of environments: {n_envs}")
print(f"Total iterations: {iterations}")
print("=" * 50)

try:
    RL2_training_loop(
        policy_network, 
        value_network, 
        task_factory, 
        trials, 
        episodes_per_trial, 
        horizon, 
        gamma,
        gae_lambda, 
        num_epochs, 
        clip_epsilon, 
        mini_batch_size, 
        entropy_coeff, 
        gradient_max_norm, 
        policy_optimizer_args,
        value_optimizer_args, 
        device, 
        use_wandb=use_wandb,
        tbptt_chunk_size=tbptt_chunk_size
    )
            
except KeyboardInterrupt:
    print("\nTraining interrupted by user")
finally:
    if use_wandb:
        wandb.finish()
    
    # Save models
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    directory = Path(f"models/metaworld_rl2_{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)
    
    model_name = f'metaworld_ml10_rl2'
    policy_name = f'{model_name}_policy.pth'
    value_net_name = f'{model_name}_value_function.pth'
    
    torch.save(policy_network.state_dict(), directory / policy_name)
    torch.save(value_network.state_dict(), directory / value_net_name)
    print(f"\nModels saved to: {directory}")
    print("Training completed")

print("\nFinal policy params sample:")
for name, param in list(policy_network.named_parameters())[:2]:
    print(f"{name}: {param.data.flatten()[:5]}")

#######################################
##          EVALUATION LOOP          ##
#######################################

try:

    print("\n=== Starting Evaluation ===")
    policy_network.eval()

    all_trial_rewards = []
    all_trial_successes = []

    for trial in range(eval_trials):
        print(f"\n{'='*50}")
        print(f"EVALUATION TRIAL {trial + 1}/{eval_trials}")

        # Choose task distribution
        if evaluate_inside_distribution:
            # Sample from training distribution
            print("Testing on IN-DISTRIBUTION task")
            eval_task = train_tasks[np.random.randint(len(train_tasks))]
        else:
            # Out-of-distribution task (test set)
            print("Testing on OUT-OF-DISTRIBUTION task (test set)")
            eval_task = test_tasks[np.random.randint(len(test_tasks))]

        # Create render environment
        env_cls = env_classes[eval_task]
        render_env = env_cls(render_mode="human")
        render_env.set_task(eval_task)

        num_actions = determine_action_number(render_env)
        action_type = determine_action_type(render_env)

        # Reset hidden state at the START of trial (NOT between episodes)
        # This is key for RL² - hidden state persists across episodes in a trial
        policy_network.reset_hidden_state(batch_size=1, device=device)

        trial_episode_rewards = []
        trial_episode_successes = []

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
            episode_success = False
            done = False

            # Convert obs to tensor
            obs = torch.from_numpy(obs).float().to(device)

            # At episode start, set prev_dones to 1.0 to signal new episode
            prev_dones = torch.ones(1, 1).to(device)

            step_count = 0
            while not done and step_count < horizon:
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

                # Track success
                if 'success' in info:
                    episode_success = episode_success or info['success']

                done = terminated or truncated
                step_count += 1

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
            trial_episode_successes.append(episode_success)
            print(f"  Episode {episode + 1}/{eval_episodes_per_trial} - Reward: {episode_reward:.2f}, Success: {episode_success}")

        # Trial statistics
        trial_mean_reward = np.mean(trial_episode_rewards)
        trial_std_reward = np.std(trial_episode_rewards)
        trial_success_rate = np.mean(trial_episode_successes)
        all_trial_rewards.append(trial_episode_rewards)
        all_trial_successes.append(trial_episode_successes)

        print(f"\nTrial {trial + 1} Summary:")
        print(f"  Mean Reward: {trial_mean_reward:.2f} ± {trial_std_reward:.2f}")
        print(f"  Success Rate: {trial_success_rate:.2%}")
        print(f"  Adaptation: First episode = {trial_episode_rewards[0]:.2f}, Last episode = {trial_episode_rewards[-1]:.2f}")

        render_env.close()

    # Overall evaluation statistics
    print(f"\n{'='*50}")
    print(f"=== OVERALL EVALUATION RESULTS ===")
    print(f"{'='*50}")

    all_rewards = [r for trial in all_trial_rewards for r in trial]
    all_successes = [s for trial in all_trial_successes for s in trial]
    trial_means = [np.mean(trial) for trial in all_trial_rewards]
    trial_success_rates = [np.mean(trial) for trial in all_trial_successes]

    print(f"\nAcross all {eval_trials} trials:")
    print(f"  Overall Mean Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"  Overall Min Reward: {np.min(all_rewards):.2f}")
    print(f"  Overall Max Reward: {np.max(all_rewards):.2f}")
    print(f"  Overall Success Rate: {np.mean(all_successes):.2%}")

    print(f"\nPer-trial statistics:")
    print(f"  Mean of trial means: {np.mean(trial_means):.2f} ± {np.std(trial_means):.2f}")
    print(f"  Best trial mean: {np.max(trial_means):.2f}")
    print(f"  Worst trial mean: {np.min(trial_means):.2f}")
    print(f"  Mean success rate: {np.mean(trial_success_rates):.2%} ± {np.std(trial_success_rates):.2%}")

    # Adaptation analysis (key metric for RL²!)
    first_episodes = [trial[0] for trial in all_trial_rewards]
    last_episodes = [trial[-1] for trial in all_trial_rewards]

    print(f"\nAdaptation Analysis (KEY RL² METRIC):")
    print(f"  First episodes mean: {np.mean(first_episodes):.2f} ± {np.std(first_episodes):.2f}")
    print(f"  Last episodes mean: {np.mean(last_episodes):.2f} ± {np.std(last_episodes):.2f}")
    print(f"  Average improvement: {np.mean(last_episodes) - np.mean(first_episodes):.2f}")
    print(f"  Improvement shows in-episode adaptation via RL²!")
except KeyboardInterrupt:
    pass
finally:
    render_env.close()