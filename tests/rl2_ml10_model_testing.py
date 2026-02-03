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
import torch
import torch.nn as nn
import numpy as np
import metaworld

#######################################
##         DEVICE & ENV SETUP        ##
#######################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create MetaWorld ML10 environment
ml10 = metaworld.ML10()

# Collect all training tasks from all 10 task types
train_tasks = []
test_tasks = []
env_classes = {}

print("\n=== Loading ML10 Tasks ===")
print("Training tasks:")
for task_name, env_cls in ml10.train_classes.items():
    tasks = [task for task in ml10.train_tasks if task.env_name == task_name]
    train_tasks.extend(tasks)
    print(f"  {task_name}: {len(tasks)} variations")
    for task in tasks:
        env_classes[task] = env_cls

print("\nTest tasks:")
for task_name, env_cls in ml10.test_classes.items():
    tasks = [task for task in ml10.test_tasks if task.env_name == task_name]
    test_tasks.extend(tasks)
    print(f"  {task_name}: {len(tasks)} variations")
    for task in tasks:
        env_classes[task] = env_cls

print(f"\nTotal training task variations: {len(train_tasks)}")
print(f"Total test task variations: {len(test_tasks)}")

# Create a sample environment to get observation/action space
sample_task = train_tasks[0]
sample_env = env_classes[sample_task]()
sample_env.set_task(sample_task)
obs_space = sample_env.observation_space
act_space = sample_env.action_space

# Get dimensions
if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

# RL² network input: obs + prev_action + prev_reward + prev_done
if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n + out_features + 2
else:
    in_features = obs_space.shape[0] + out_features + 2

print(f"\nObservation dim: {obs_space.shape[0]}")
print(f"Action dim: {out_features}")
print(f"RL² network input dim: {in_features} (obs + prev_action + prev_reward + prev_done)")

sample_env.close()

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

print("\nGRU Policy Network initialized")

#######################################
##          LOAD TRAINED MODEL       ##
#######################################

# Update this path to your trained RL² model
model_path = "models/metaworld_rl2_ml10_best_maybe/metaworld_ml10_rl2_policy.pth"

# Load the trained weights
policy_network.load_state_dict(torch.load(model_path, map_location=device))
policy_network.to(device)
policy_network.eval()

print(f"Loaded RL² model from: {model_path}")

#######################################
##        EVALUATION SETTINGS        ##
#######################################

eval_trials = 10  # More trials since we have 10 different task types
eval_episodes_per_trial = 9
horizon = 300
evaluate_inside_distribution = False  # Set to False to test on held-out test tasks
render_visualization = True  # Set to False for faster evaluation without rendering
evaluate_specific_tasks = None  # Set to list of task names to evaluate only specific tasks, e.g., ['pick-place-v2', 'push-v2']

#######################################
##          EVALUATION LOOP          ##
#######################################

try:
    print("\n" + "="*70)
    print("=== Starting RL² ML10 Evaluation ===")
    print("="*70)
    print(f"Trials: {eval_trials}")
    print(f"Episodes per trial: {eval_episodes_per_trial}")
    print(f"Horizon: {horizon}")
    print(f"Distribution: {'IN-DISTRIBUTION' if evaluate_inside_distribution else 'OUT-OF-DISTRIBUTION'}")
    print(f"Rendering: {'ON' if render_visualization else 'OFF'}")
    print("="*70)

    all_trial_rewards = []
    all_trial_successes = []
    task_type_performance = {}  # Track performance per task type

    # Choose task pool
    task_pool = train_tasks if evaluate_inside_distribution else test_tasks
    
    # Filter by specific tasks if requested
    if evaluate_specific_tasks is not None:
        task_pool = [t for t in task_pool if t.env_name in evaluate_specific_tasks]
        print(f"\nEvaluating only on tasks: {evaluate_specific_tasks}")
        print(f"Filtered task pool size: {len(task_pool)}")

    for trial in range(eval_trials):
        print(f"\n{'='*70}")
        print(f"EVALUATION TRIAL {trial + 1}/{eval_trials}")
        print(f"{'='*70}")

        # Sample a random task
        eval_task = task_pool[np.random.randint(len(task_pool))]
        task_name = eval_task.env_name
        
        print(f"Task type: {task_name}")
        print(f"Task variation: {eval_task}")

        # Initialize task type tracking
        if task_name not in task_type_performance:
            task_type_performance[task_name] = {
                'rewards': [],
                'successes': [],
                'adaptations': []
            }

        # Create environment (with or without rendering)
        env_cls = env_classes[eval_task]
        if render_visualization:
            render_env = env_cls(render_mode="human")
        else:
            render_env = env_cls()
        render_env.set_task(eval_task)

        num_actions = determine_action_number(render_env)
        action_type = determine_action_type(render_env)

        # CRITICAL FOR RL²: Reset hidden state at the START of trial (NOT between episodes)
        # This allows the agent to build up memory across episodes in the trial
        policy_network.reset_hidden_state(batch_size=1, device=device)

        trial_episode_rewards = []
        trial_episode_successes = []

        # Initialize previous action/reward/done for first step of first episode
        if isinstance(render_env.action_space, gym.spaces.Discrete):
            prev_actions = torch.zeros(1, num_actions).to(device)
        else:  # continuous
            prev_actions = torch.zeros(1, num_actions).to(device)
        prev_rewards = torch.zeros(1, 1).to(device)
        prev_dones = torch.ones(1, 1).to(device)  # Signal trial start

        for episode in range(eval_episodes_per_trial):
            obs, _ = render_env.reset()
            episode_reward = 0
            episode_success = False
            done = False

            # Convert obs to tensor
            obs = torch.from_numpy(obs).float().to(device)

            # At episode start (but NOT trial start after episode 0), 
            # set prev_dones to 1.0 to signal new episode
            if episode > 0:
                prev_dones = torch.ones(1, 1).to(device)

            step_count = 0
            while not done and step_count < horizon:
                # Construct RL² network input (obs + prev_action + prev_reward + prev_done)
                network_input = RL2_policy_input_creator(
                    obs, prev_actions, prev_rewards, prev_dones, 
                    action_type, num_actions, device=device
                )

                # Get deterministic action (argmax policy for evaluation)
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

                # Update for next step
                obs = torch.from_numpy(next_obs).float().to(device)

                # Convert action to tensor for next network input
                if action_type == "continuous":
                    prev_actions = torch.from_numpy(action).float().unsqueeze(0).to(device)
                else:
                    prev_actions = torch.zeros(1, num_actions).to(device)
                    prev_actions[0, action] = 1.0

                prev_rewards = torch.tensor([[reward]], dtype=torch.float32).to(device)
                prev_dones = torch.tensor([[float(done)]], dtype=torch.float32).to(device)

                if render_visualization:
                    render_env.render()

            trial_episode_rewards.append(episode_reward)
            trial_episode_successes.append(episode_success)
            print(f"  Episode {episode + 1}/{eval_episodes_per_trial} - Reward: {episode_reward:.2f}, Success: {episode_success}, Steps: {step_count}")

        # Trial statistics
        trial_mean_reward = np.mean(trial_episode_rewards)
        trial_std_reward = np.std(trial_episode_rewards)
        trial_success_rate = np.mean(trial_episode_successes)
        adaptation = trial_episode_rewards[-1] - trial_episode_rewards[0]
        
        all_trial_rewards.append(trial_episode_rewards)
        all_trial_successes.append(trial_episode_successes)
        
        # Track per-task-type performance
        task_type_performance[task_name]['rewards'].append(trial_mean_reward)
        task_type_performance[task_name]['successes'].append(trial_success_rate)
        task_type_performance[task_name]['adaptations'].append(adaptation)

        print(f"\nTrial {trial + 1} Summary ({task_name}):")
        print(f"  Mean Reward: {trial_mean_reward:.2f} ± {trial_std_reward:.2f}")
        print(f"  Success Rate: {trial_success_rate:.2%}")
        print(f"  Adaptation: First episode = {trial_episode_rewards[0]:.2f}, Last episode = {trial_episode_rewards[-1]:.2f}")
        
        # Check if adaptation is happening
        if adaptation > 0:
            print(f"  ✓ Positive adaptation! (+{adaptation:.2f})")
        else:
            print(f"  ✗ No adaptation observed ({adaptation:.2f})")

        render_env.close()

    # Overall evaluation statistics
    print(f"\n{'='*70}")
    print(f"=== OVERALL EVALUATION RESULTS ===")
    print(f"{'='*70}")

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

    # Adaptation analysis (KEY RL² METRIC!)
    first_episodes = [trial[0] for trial in all_trial_rewards]
    last_episodes = [trial[-1] for trial in all_trial_rewards]

    print(f"\n{'='*70}")
    print(f"=== ADAPTATION ANALYSIS (KEY RL² METRIC) ===")
    print(f"{'='*70}")
    print(f"  First episodes mean: {np.mean(first_episodes):.2f} ± {np.std(first_episodes):.2f}")
    print(f"  Last episodes mean: {np.mean(last_episodes):.2f} ± {np.std(last_episodes):.2f}")
    print(f"  Average improvement: {np.mean(last_episodes) - np.mean(first_episodes):.2f}")
    
    # Statistical significance
    improvement_per_trial = [trial[-1] - trial[0] for trial in all_trial_rewards]
    positive_adaptations = sum(1 for imp in improvement_per_trial if imp > 0)
    print(f"  Trials with positive adaptation: {positive_adaptations}/{eval_trials} ({100*positive_adaptations/eval_trials:.1f}%)")
    
    if np.mean(last_episodes) > np.mean(first_episodes):
        print(f"\n  ✓ SUCCESS! The RL² agent shows clear adaptation within trials!")
        print(f"    This demonstrates the agent has learned a 'fast RL algorithm'")
        print(f"    that allows it to quickly adapt to new task variations.")
    else:
        print(f"\n  ✗ WARNING: No clear adaptation observed.")
        print(f"    The agent may not have learned to leverage episode history.")
        print(f"    Consider training longer or adjusting hyperparameters.")

    # Per-task-type analysis
    print(f"\n{'='*70}")
    print(f"=== PER-TASK-TYPE PERFORMANCE ===")
    print(f"{'='*70}")
    
    for task_name in sorted(task_type_performance.keys()):
        perf = task_type_performance[task_name]
        if len(perf['rewards']) > 0:
            mean_reward = np.mean(perf['rewards'])
            mean_success = np.mean(perf['successes'])
            mean_adaptation = np.mean(perf['adaptations'])
            n_trials = len(perf['rewards'])
            
            print(f"\n{task_name} (n={n_trials} trials):")
            print(f"  Mean Reward: {mean_reward:.2f} ± {np.std(perf['rewards']):.2f}")
            print(f"  Success Rate: {mean_success:.2%}")
            print(f"  Mean Adaptation: {mean_adaptation:.2f}")
            
            if mean_adaptation > 0:
                print(f"  ✓ Shows adaptation")
            else:
                print(f"  ✗ No adaptation")

    # Summary of best and worst performing tasks
    if len(task_type_performance) > 0:
        task_means = [(name, np.mean(perf['rewards'])) for name, perf in task_type_performance.items() if len(perf['rewards']) > 0]
        if len(task_means) > 0:
            task_means_sorted = sorted(task_means, key=lambda x: x[1], reverse=True)
            
            print(f"\n{'='*70}")
            print("Best performing tasks:")
            for i, (task_name, mean_reward) in enumerate(task_means_sorted[:3]):
                print(f"  {i+1}. {task_name}: {mean_reward:.2f}")
            
            print("\nWorst performing tasks:")
            for i, (task_name, mean_reward) in enumerate(reversed(task_means_sorted[-3:])):
                print(f"  {i+1}. {task_name}: {mean_reward:.2f}")

    print(f"\n{'='*70}")
    print("Evaluation complete!")
    print(f"{'='*70}")

except KeyboardInterrupt:
    print("\nEvaluation interrupted by user")
except Exception as e:
    print(f"\nError during evaluation: {e}")
    import traceback
    traceback.print_exc()
finally:
    if 'render_env' in locals():
        render_env.close()