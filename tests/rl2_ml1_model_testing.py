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
import wandb

#######################################
##         DEVICE & ENV SETUP        ##
#######################################

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create MetaWorld environment
ml1 = metaworld.ML1('pick-place-v3')

task_name = 'pick-place-v3'
env_cls = ml1.train_classes[task_name]

# Get training and test tasks
train_tasks = [task for task in ml1.train_tasks]
test_tasks = [task for task in ml1.test_tasks]

print(f"Task: {task_name}")
print(f"Number of training task variations: {len(train_tasks)}")
print(f"Number of test task variations: {len(test_tasks)}")

# Create a sample environment to get observation/action space
sample_env = env_cls()
sample_env.set_task(train_tasks[0])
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

print(f"Observation dim: {obs_space.shape[0]}")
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
    use_layer_norm=True
)

print("GRU Policy Network initialized")

#######################################
##          LOAD TRAINED MODEL       ##
#######################################

# Update this path to your trained RL² model
model_path = "models/metaworld_rl2_ml1_first_somewhat_success/metaworld_pick-place-v3_rl2_policy.pth"

# Load the trained weights
policy_network.load_state_dict(torch.load(model_path, map_location=device))
policy_network.to(device)
policy_network.eval()

print(f"Loaded RL² model from: {model_path}")

#######################################
##        EVALUATION SETTINGS        ##
#######################################

eval_trials = 5
eval_episodes_per_trial = 10
horizon = 300
n_envs = 30
evaluate_inside_distribution = False  # Set to False to test on held-out test tasks

#######################################
##      TASK FACTORY CREATION        ##
#######################################

eval_tasks = train_tasks if evaluate_inside_distribution else test_tasks

eval_task_specs = []
for task in eval_tasks:
    eval_task_specs.append(
        TaskSpec(
            env_ctor=env_cls,
            kwargs={},
            task=task,
            weight=1.0
        )
    )

eval_task_factory = TaskFactory(
    task_specs=eval_task_specs,
    num_envs=n_envs,
)

#######################################
##        WANDB INITIALIZATION       ##
#######################################

wandb.init(
    project="metaworld-rl2-evaluation",
    name=f"eval_{task_name}_{'in_dist' if evaluate_inside_distribution else 'ood'}_batch",
    config={
        "eval_trials": eval_trials,
        "eval_episodes_per_trial": eval_episodes_per_trial,
        "horizon": horizon,
        "n_envs": n_envs,
        "evaluate_inside_distribution": evaluate_inside_distribution,
        "model_path": model_path,
        "task_name": task_name,
    }
)

#######################################
##          EVALUATION LOOP          ##
#######################################

try:
    print("\n=== Starting RL² Evaluation ===")
    print(f"Trials: {eval_trials}")
    print(f"Episodes per trial: {eval_episodes_per_trial}")
    print(f"Horizon: {horizon}")
    print(f"Num envs: {n_envs}")
    print(f"Distribution: {'IN-DISTRIBUTION' if evaluate_inside_distribution else 'OUT-OF-DISTRIBUTION'}")
    print("=" * 50)

    all_trial_rewards = []
    all_trial_successes = []
    all_episode_rewards = []
    all_episode_success_percentages = []
    all_episode_steps = []

    global_episode = 0  # monotonically increasing step counter for wandb

    for trial in range(eval_trials):
        print(f"\n{'='*50}")
        print(f"EVALUATION TRIAL {trial + 1}/{eval_trials}")

        # Sample a batch of tasks
        current_env = eval_task_factory.sample()

        num_actions = determine_action_number(current_env)
        action_type = determine_action_type(current_env)

        # CRITICAL FOR RL²: Reset hidden state at the START of trial (NOT between episodes)
        # This allows the agent to build up memory across episodes in the trial
        policy_network.reset_hidden_state(batch_size=n_envs, device=device)

        trial_episode_rewards = []
        trial_episode_success_percentages = []

        # Initialize previous action/reward/done for first step of first episode
        if isinstance(current_env.action_space, gym.spaces.Discrete):
            prev_actions = torch.zeros(n_envs, num_actions).to(device)
        else:  # continuous
            prev_actions = torch.zeros(n_envs, num_actions).to(device)
        prev_rewards = torch.zeros(n_envs, 1).to(device)
        prev_dones = torch.ones(n_envs, 1).to(device)  # Signal trial start

        for episode in range(eval_episodes_per_trial):
            obs, _ = current_env.reset()
            episode_rewards = np.zeros(n_envs)
            envs_ever_succeeded = np.zeros(n_envs, dtype=bool)
            done = np.zeros(n_envs, dtype=bool)

            # Convert obs to tensor
            obs = torch.from_numpy(obs).float().to(device)

            # At episode start (but NOT trial start after episode 0), 
            # set prev_dones to 1.0 to signal new episode
            if episode > 0:
                prev_dones = torch.ones(n_envs, 1).to(device)

            step_count = 0
            while not done.all() and step_count < horizon:
                # Construct RL² network input (obs + prev_action + prev_reward + prev_done)
                network_input = RL2_policy_input_creator(
                    obs, prev_actions, prev_rewards, prev_dones, 
                    action_type, num_actions, device=device
                )

                # Get deterministic action (argmax policy for evaluation)
                with torch.no_grad():
                    actions = policy_network.get_deterministic_argmax_action(network_input)

                # Step the environment
                next_obs, rewards, terminateds, truncateds, infos = current_env.step(actions)
                episode_rewards += rewards

                # Track success
                if 'success' in infos:
                    success_mask = np.array(infos['success']).astype(bool)
                    envs_ever_succeeded |= success_mask

                done = terminateds | truncateds
                step_count += 1

                # Update for next step
                obs = torch.from_numpy(next_obs).float().to(device)

                # Convert action to tensor for next network input
                if action_type == "continuous":
                    prev_actions = torch.from_numpy(actions).float().to(device)
                else:
                    prev_actions = torch.zeros(n_envs, num_actions).to(device)
                    for i, action in enumerate(actions):
                        prev_actions[i, action] = 1.0

                prev_rewards = torch.from_numpy(rewards).float().unsqueeze(1).to(device)
                prev_dones = torch.from_numpy(done.astype(np.float32)).unsqueeze(1).to(device)

            episode_mean_reward = np.mean(episode_rewards)
            episode_success_percentage = envs_ever_succeeded.mean() * 100

            trial_episode_rewards.append(episode_mean_reward)
            trial_episode_success_percentages.append(episode_success_percentage)
            all_episode_rewards.append(episode_mean_reward)
            all_episode_success_percentages.append(episode_success_percentage)
            all_episode_steps.append(step_count)

            print(f"  Episode {episode + 1}/{eval_episodes_per_trial} - Mean Reward: {episode_mean_reward:.2f}, Success: {episode_success_percentage:.1f}%, Steps: {step_count}")

            wandb.log({
                "episode_reward": episode_mean_reward,
                "episode_success_percentage": episode_success_percentage,
                "episode_steps": step_count,
                "trial_number": trial + 1,
                "episode_in_trial": episode + 1,
            }, step=global_episode)
            global_episode += 1

        # Trial statistics
        trial_mean_reward = np.mean(trial_episode_rewards)
        trial_std_reward = np.std(trial_episode_rewards)
        trial_mean_success = np.mean(trial_episode_success_percentages)
        all_trial_rewards.append(trial_episode_rewards)
        all_trial_successes.append(trial_episode_success_percentages)

        print(f"\nTrial {trial + 1} Summary:")
        print(f"  Mean Reward: {trial_mean_reward:.2f} ± {trial_std_reward:.2f}")
        print(f"  Success Rate: {trial_mean_success:.1f}%")
        print(f"  Adaptation: First episode = {trial_episode_rewards[0]:.2f}, Last episode = {trial_episode_rewards[-1]:.2f}")
        
        # Check if adaptation is happening
        if trial_episode_rewards[-1] > trial_episode_rewards[0]:
            print(f"  ✓ Positive adaptation! (+{trial_episode_rewards[-1] - trial_episode_rewards[0]:.2f})")
        else:
            print(f"  ✗ No adaptation observed ({trial_episode_rewards[-1] - trial_episode_rewards[0]:.2f})")

        current_env.close()

    # Overall evaluation statistics
    print(f"\n{'='*50}")
    print(f"=== OVERALL EVALUATION RESULTS ===")
    print(f"{'='*50}")

    all_rewards = [r for trial in all_trial_rewards for r in trial]
    all_successes = [s for trial in all_trial_successes for s in trial]
    trial_means = [np.mean(trial) for trial in all_trial_rewards]
    trial_success_rates = [np.mean(trial) for trial in all_trial_successes]

    overall_mean = np.mean(all_rewards)
    overall_std = np.std(all_rewards)
    overall_success_rate = np.mean(all_successes)

    print(f"\nAcross all {eval_trials} trials:")
    print(f"  Overall Mean Reward: {overall_mean:.2f} ± {overall_std:.2f}")
    print(f"  Overall Min Reward: {np.min(all_rewards):.2f}")
    print(f"  Overall Max Reward: {np.max(all_rewards):.2f}")
    print(f"  Overall Success Rate: {overall_success_rate:.1f}%")

    print(f"\nPer-trial statistics:")
    print(f"  Mean of trial means: {np.mean(trial_means):.2f} ± {np.std(trial_means):.2f}")
    print(f"  Best trial mean: {np.max(trial_means):.2f}")
    print(f"  Worst trial mean: {np.min(trial_means):.2f}")
    print(f"  Mean success rate: {np.mean(trial_success_rates):.1f}% ± {np.std(trial_success_rates):.1f}%")

    # Adaptation analysis (KEY RL² METRIC!)
    first_episodes = [trial[0] for trial in all_trial_rewards]
    last_episodes = [trial[-1] for trial in all_trial_rewards]
    adaptation = np.mean(last_episodes) - np.mean(first_episodes)

    print(f"\n{'='*50}")
    print(f"=== ADAPTATION ANALYSIS (KEY RL² METRIC) ===")
    print(f"{'='*50}")
    print(f"  First episodes mean: {np.mean(first_episodes):.2f} ± {np.std(first_episodes):.2f}")
    print(f"  Last episodes mean: {np.mean(last_episodes):.2f} ± {np.std(last_episodes):.2f}")
    print(f"  Average improvement: {adaptation:.2f}")
    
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

    print(f"\n{'='*50}")
    print("Evaluation complete!")
    print(f"{'='*50}")

    wandb.summary["overall_mean_reward"] = overall_mean
    wandb.summary["overall_std_reward"] = overall_std
    wandb.summary["min_reward"] = np.min(all_rewards)
    wandb.summary["max_reward"] = np.max(all_rewards)
    wandb.summary["mean_steps"] = np.mean(all_episode_steps)
    wandb.summary["overall_success_rate"] = overall_success_rate
    wandb.summary["adaptation_first_mean"] = np.mean(first_episodes)
    wandb.summary["adaptation_last_mean"] = np.mean(last_episodes)
    wandb.summary["adaptation_improvement"] = adaptation
    wandb.summary["positive_adaptation_rate"] = positive_adaptations / eval_trials

    summary_data = []
    for i, (trial_rewards, trial_successes) in enumerate(zip(all_trial_rewards, all_trial_successes)):
        summary_data.append([
            i + 1,
            np.mean(trial_rewards),
            np.std(trial_rewards),
            trial_rewards[0],
            trial_rewards[-1],
            trial_rewards[-1] - trial_rewards[0],
            np.mean(trial_successes)
        ])

    wandb.log({"trial_summary": wandb.Table(
        columns=["Trial", "Mean", "Std", "First", "Last", "Δ", "Success Rate (%)"],
        data=summary_data
    )})

    print(f"\n✓ Complete! View results: {wandb.run.url}")

except KeyboardInterrupt:
    print("\nEvaluation interrupted by user")
except Exception as e:
    print(f"\nError during evaluation: {e}")
    import traceback
    traceback.print_exc()
finally:
    if 'current_env' in locals():
        current_env.close()
    wandb.finish()