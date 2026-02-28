import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
import metaworld
import wandb

from RL2.TaskFactory import TaskSpec, TaskFactory
from RL2.PolicyNetwork import GRUPolicyNetwork
from RL2.RL2 import RL2_policy_input_creator
from RL2.eval_utils import evaluate_rendered_rl2, evaluate_batched_rl2

# ===========================================================================
#  FLAGS  —  change these to control evaluation behaviour
# ===========================================================================

RENDER          = True    # True → rendered single env per trial | False → batched no-render
IN_DISTRIBUTION = False   # True → train tasks                   | False → OOD test tasks
USE_WANDB       = False   # True → log to W&B

network_input_creator = RL2_policy_input_creator

# Eval settings
EVAL_TRIALS          = 10   # number of trials (one randomly sampled task each)
EPISODES_PER_TRIAL   = 9    # episodes per trial (hidden state persists within trial)
HORIZON              = 300
N_ENVS               = 30   # parallel envs (RENDER=False only)
SPECIFIC_TASKS       = None  # e.g. ['pick-place-v2', 'push-v2'] or None for all

MODEL_PATH = "models/metaworld_rl2_ml10_inital_policy/metaworld_ml10_rl2_policy.pth"

# ===========================================================================
#  DEVICE & ML10 SETUP
# ===========================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

ml10 = metaworld.ML10()

# Build task lists and a task→env_cls lookup
train_tasks, test_tasks, env_classes = [], [], {}

print("\n=== Loading ML10 Tasks ===")
print("Training tasks:")
for task_name, env_cls in ml10.train_classes.items():
    tasks = [t for t in ml10.train_tasks if t.env_name == task_name]
    train_tasks.extend(tasks)
    print(f"  {task_name}: {len(tasks)} variations")
    for t in tasks:
        env_classes[t] = env_cls

print("Test tasks:")
for task_name, env_cls in ml10.test_classes.items():
    tasks = [t for t in ml10.test_tasks if t.env_name == task_name]
    test_tasks.extend(tasks)
    print(f"  {task_name}: {len(tasks)} variations")
    for t in tasks:
        env_classes[t] = env_cls

print(f"\nTotal train variations: {len(train_tasks)}  |  test: {len(test_tasks)}")

task_pool = train_tasks if IN_DISTRIBUTION else test_tasks
if SPECIFIC_TASKS is not None:
    task_pool = [t for t in task_pool if t.env_name in SPECIFIC_TASKS]
    print(f"Filtered to {len(task_pool)} variations for tasks: {SPECIFIC_TASKS}")

dist_label = "in_dist" if IN_DISTRIBUTION else "ood"
mode_label = "rendered" if RENDER else "batched"

# ===========================================================================
#  NETWORK SETUP  —  must match training architecture exactly
# ===========================================================================

_tmp_task = task_pool[0]
_tmp_env  = env_classes[_tmp_task]()
_tmp_env.set_task(_tmp_task)
obs_space = _tmp_env.observation_space
act_space = _tmp_env.action_space
_tmp_env.close()

in_features  = obs_space.shape[0] if not isinstance(obs_space, gym.spaces.Discrete) else obs_space.n
out_features = act_space.shape[0] if not isinstance(act_space, gym.spaces.Discrete) else act_space.n
rl2_input_dim = in_features + out_features + 2
print(f"Obs dim: {in_features}  |  Act dim: {out_features}  |  RL² input dim: {rl2_input_dim}")

policy_gru = nn.GRU(
    input_size=rl2_input_dim,
    hidden_size=256,
    num_layers=2,
    batch_first=True,
)
policy_network = GRUPolicyNetwork(
    action_space=act_space,
    gru_net=policy_gru,
)

policy_network.load_state_dict(torch.load(MODEL_PATH, map_location=device))
policy_network.to(device)
print(f"Loaded model: {MODEL_PATH}")

# ===========================================================================
#  W&B INIT
# ===========================================================================

if USE_WANDB:
    wandb.init(
        project="metaworld-rl2-evaluation",
        name=f"eval_ml10_{dist_label}_{mode_label}",
        config={
            "render":             RENDER,
            "in_distribution":    IN_DISTRIBUTION,
            "eval_trials":        EVAL_TRIALS,
            "episodes_per_trial": EPISODES_PER_TRIAL,
            "horizon":            HORIZON,
            "n_envs":             1 if RENDER else N_ENVS,
            "specific_tasks":     SPECIFIC_TASKS,
            "model_path":         MODEL_PATH,
        }
    )

# ===========================================================================
#  EVALUATION
#  ML10 has a different env_cls per task type, so we run one trial at a time,
#  passing the correct env_cls for the sampled task. Per-task-type tracking
#  is done here in the script after each trial returns.
# ===========================================================================

all_trial_rewards:      list[list[float]] = []
all_trial_success_pcts: list[list[float]] = []
all_episode_steps:      list[int]         = []
task_type_performance:  dict              = {}
global_episode = 0

try:
    print(f"\n{'='*70}")
    print(f"=== Starting RL² ML10 Evaluation ===")
    print(f"{'='*70}")
    print(f"Trials: {EVAL_TRIALS}  |  Episodes/trial: {EPISODES_PER_TRIAL}  |  Horizon: {HORIZON}")
    print(f"Distribution: {'IN-DIST' if IN_DISTRIBUTION else 'OOD'}  |  Render: {RENDER}")
    print(f"{'='*70}")

    for trial in range(EVAL_TRIALS):
        # Sample one task and get its env_cls
        eval_task  = task_pool[np.random.randint(len(task_pool))]
        task_name  = eval_task.env_name
        trial_env_cls = env_classes[eval_task]

        print(f"\n{'='*70}\nTrial {trial + 1}/{EVAL_TRIALS}  [{task_name}]")

        if RENDER:
            trial_results = evaluate_rendered_rl2(
                policy_network, trial_env_cls, [eval_task], network_input_creator,
                eval_trials=1,
                episodes_per_trial=EPISODES_PER_TRIAL,
                horizon=HORIZON,
                device=device,
            )
        else:
            task_specs   = [TaskSpec(env_ctor=trial_env_cls, kwargs={}, task=eval_task, weight=1.0)]
            task_factory = TaskFactory(task_specs=task_specs, num_envs=N_ENVS)

            trial_results = evaluate_batched_rl2(
                policy_network, network_input_creator, task_factory,
                eval_trials=1,
                episodes_per_trial=EPISODES_PER_TRIAL,
                horizon=HORIZON,
                n_envs=N_ENVS,
                device=device,
            )

        # Both functions return the same dict structure — pull out trial 0
        t_rewards  = trial_results["all_trial_rewards"][0]
        t_successes = trial_results["all_trial_success_pcts"][0]
        t_steps    = trial_results["all_episode_steps"]

        all_trial_rewards.append(t_rewards)
        all_trial_success_pcts.append(t_successes)
        all_episode_steps.extend(t_steps)

        # Per-task-type tracking
        if task_name not in task_type_performance:
            task_type_performance[task_name] = {"rewards": [], "success_pcts": []}
        task_type_performance[task_name]["rewards"].append(float(np.mean(t_rewards)))
        task_type_performance[task_name]["success_pcts"].append(float(np.mean(t_successes)))

        if USE_WANDB:
            for ep_idx, (r, s, steps) in enumerate(zip(t_rewards, t_successes, t_steps)):
                wandb.log({
                    "episode_reward":             r,
                    "episode_success_percentage": s,
                    "episode_steps":              steps,
                    "trial_number":               trial + 1,
                    "episode_in_trial":           ep_idx + 1,
                    "task_name":                  task_name,
                }, step=global_episode)
                global_episode += 1

    # ===========================================================================
    #  OVERALL SUMMARY
    # ===========================================================================

    flat_rewards      = [r for t in all_trial_rewards      for r in t]
    flat_success_pcts = [s for t in all_trial_success_pcts for s in t]
    trial_means       = [np.mean(t) for t in all_trial_rewards]

    print(f"\n{'='*70}")
    print(f"=== OVERALL EVALUATION RESULTS ===")
    print(f"{'='*70}")
    print(f"  Overall Mean Reward : {np.mean(flat_rewards):.2f} ± {np.std(flat_rewards):.2f}")
    print(f"  Min / Max Reward    : {np.min(flat_rewards):.2f} / {np.max(flat_rewards):.2f}")
    print(f"  Overall Success Rate: {np.mean(flat_success_pcts):.1f}%")
    print(f"  Mean of trial means : {np.mean(trial_means):.2f} ± {np.std(trial_means):.2f}")

    # Per-task-type breakdown
    print(f"\n{'='*70}")
    print(f"=== PER-TASK-TYPE PERFORMANCE ===")
    print(f"{'='*70}")

    task_means = []
    for name in sorted(task_type_performance.keys()):
        perf = task_type_performance[name]
        mean_r = float(np.mean(perf["rewards"]))
        mean_s = float(np.mean(perf["success_pcts"]))
        task_means.append((name, mean_r, mean_s))
        print(
            f"  {name} (n={len(perf['rewards'])}) | "
            f"Reward: {mean_r:.2f} ± {np.std(perf['rewards']):.2f} | "
            f"Success: {mean_s:.1f}%"
        )

    task_means_sorted = sorted(task_means, key=lambda x: x[1], reverse=True)
    print(f"\n  Best : {task_means_sorted[0][0]}  ({task_means_sorted[0][1]:.2f})")
    print(f"  Worst: {task_means_sorted[-1][0]}  ({task_means_sorted[-1][1]:.2f})")

    if USE_WANDB:
        wandb.summary["overall_mean_reward"]  = float(np.mean(flat_rewards))
        wandb.summary["overall_std_reward"]   = float(np.std(flat_rewards))
        wandb.summary["min_reward"]           = float(np.min(flat_rewards))
        wandb.summary["max_reward"]           = float(np.max(flat_rewards))
        wandb.summary["mean_steps"]           = float(np.mean(all_episode_steps))
        wandb.summary["overall_success_rate"] = float(np.mean(flat_success_pcts))

        # Per-trial summary table
        trial_data = []
        for i, (t_rewards, t_successes) in enumerate(zip(all_trial_rewards, all_trial_success_pcts)):
            trial_data.append([
                i + 1,
                float(np.mean(t_rewards)),
                float(np.std(t_rewards)),
                float(np.mean(t_successes)),
            ])
        wandb.log({"trial_summary": wandb.Table(
            columns=["Trial", "Mean Reward", "Std Reward", "Success Rate (%)"],
            data=trial_data,
        )})

        # Per-task-type summary table
        task_data = [
            [name, f"{mr:.2f}", f"{ms:.1f}%"]
            for name, mr, ms in task_means_sorted
        ]
        wandb.log({"task_type_summary": wandb.Table(
            columns=["Task", "Mean Reward", "Success Rate"],
            data=task_data,
        )})

        print(f"\n✓ W&B run: {wandb.run.url}")

except KeyboardInterrupt:
    print("\nEvaluation interrupted by user")
except Exception as e:
    print(f"\nError during evaluation: {e}")
    import traceback
    traceback.print_exc()
finally:
    if USE_WANDB:
        wandb.finish()