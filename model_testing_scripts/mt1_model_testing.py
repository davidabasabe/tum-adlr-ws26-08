import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import random
import gymnasium as gym
import torch
import torch.nn as nn
import numpy as np
import metaworld
import wandb

from RL2.TaskFactory import TaskSpec, TaskFactory
from RL2.PolicyNetwork import EncoderGRUPolicyNetwork
from RL2.eval_utils import evaluate_rendered_multitask, evaluate_batched

# ===========================================================================
#  FLAGS
# ===========================================================================

RENDER          = True
IN_DISTRIBUTION = False
USE_WANDB       = False

def simple_network_input_creator(obs, prev_actions, prev_rewards, prev_dones, 
                                  action_type, num_actions, device=None):
    return obs

network_input_creator = simple_network_input_creator

NUM_TASKS         = 10
EPISODES_PER_TASK = 1
EVAL_EPISODES     = 20
HORIZON           = 500
NUM_ENVS          = 30

MODEL_PATH = "models/metaworld_mt1_2026-02-27_16-50-39/metaworld_mt1_pick-place-v3_ppo_policy.pth"
TASK_NAME  = "pick-place-v3"

# ===========================================================================
#  DEVICE & METAWORLD SETUP
# ===========================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

mt1       = metaworld.MT1(TASK_NAME, seed=42)
env_cls   = mt1.train_classes[TASK_NAME]
all_tasks = list(mt1.train_tasks)

NUM_TEST_TASKS = 10
rng = random.Random(42)
shuffled = all_tasks.copy()
rng.shuffle(shuffled)
test_tasks  = shuffled[:NUM_TEST_TASKS]
train_tasks = shuffled[NUM_TEST_TASKS:]

dist_label = "in_dist" if IN_DISTRIBUTION else "ood"
mode_label = "rendered" if RENDER else "batched"

# ===========================================================================
#  NETWORK SETUP
# ===========================================================================

_tmp_env  = env_cls()
_tmp_env.set_task(test_tasks[0])
obs_space = _tmp_env.observation_space
act_space = _tmp_env.action_space
_tmp_env.close()

in_features  = obs_space.shape[0] if not isinstance(obs_space, gym.spaces.Discrete) else obs_space.n
out_features = act_space.shape[0] if not isinstance(act_space, gym.spaces.Discrete) else act_space.n
print(f"Observation dim: {in_features}  |  Action dim: {out_features}")

policy_encoder = nn.Sequential(
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Linear(256, 256),
    nn.ReLU(),
)
policy_gru = nn.GRU(input_size=256, hidden_size=256, num_layers=2, batch_first=True)
policy_network = EncoderGRUPolicyNetwork(
    action_space=act_space,
    gru_net=policy_gru,
    encoder=policy_encoder,
    obs_dim=in_features,
    use_layer_norm=False,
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
        name=f"eval_domain_randomisation_{dist_label}_{mode_label}",
        config={
            "render":             RENDER,
            "in_distribution":    IN_DISTRIBUTION,
            "num_tasks":          NUM_TASKS         if RENDER else None,
            "episodes_per_task":  EPISODES_PER_TASK if RENDER else None,
            "eval_episodes":      None               if RENDER else EVAL_EPISODES,
            "horizon":            HORIZON,
            "num_envs":           None               if RENDER else NUM_ENVS,
            "model_path":         MODEL_PATH,
            "task_name":          TASK_NAME,
        }
    )

# ===========================================================================
#  EVALUATION
# ===========================================================================

try:
    if RENDER:
        tasks_to_eval = (train_tasks if IN_DISTRIBUTION else test_tasks)[:NUM_TASKS]
        print(f"Evaluating {len(tasks_to_eval)} {dist_label} task variations (rendered)")

        results = evaluate_rendered_multitask(
            policy_network, env_cls, tasks_to_eval, network_input_creator,
            episodes_per_task=EPISODES_PER_TASK,
            horizon=HORIZON,
            device=device,
        )

        if USE_WANDB:
            global_episode = 0
            for task_idx, (t_rewards, t_successes, t_steps) in enumerate(zip(
                results["task_rewards"],
                results["task_success_pcts"],
                results["task_steps"],
            )):
                for ep_idx, (r, s, steps) in enumerate(zip(t_rewards, t_successes, t_steps)):
                    wandb.log({
                        "episode_reward":             r,
                        "episode_success_percentage": s,
                        "episode_steps":              steps,
                        "task_index":                 task_idx + 1,
                        "episode_in_task":            ep_idx + 1,
                    }, step=global_episode)
                    global_episode += 1

            wandb.summary["overall_mean_reward"] = results["mean_reward"]
            wandb.summary["overall_std_reward"]  = results["std_reward"]
            wandb.summary["min_reward"]          = float(np.min(results["all_rewards"]))
            wandb.summary["max_reward"]          = float(np.max(results["all_rewards"]))
            wandb.summary["mean_steps"]          = float(np.mean(results["all_success_pcts"]))
            wandb.summary["success_rate"]        = results["success_rate"]

            summary_data = []
            for i, (t_rewards, t_successes) in enumerate(zip(
                results["task_rewards"],
                results["task_success_pcts"],
            )):
                summary_data.append([
                    i + 1,
                    float(np.mean(t_rewards)),
                    float(np.std(t_rewards)),
                    float(np.mean(t_successes)),
                ])
            wandb.log({"task_summary": wandb.Table(
                columns=["Task", "Mean Reward", "Std Reward", "Success Rate (%)"],
                data=summary_data,
            )})

    else:
        print(f"Evaluating {dist_label} tasks (batched, {NUM_ENVS} envs x {EVAL_EPISODES} episodes)")

        task_specs = [
            TaskSpec(env_ctor=env_cls, kwargs={}, task=t, weight=1.0)
            for t in train_tasks
        ]
        task_factory = TaskFactory(task_specs=task_specs, num_envs=1)

        results = evaluate_batched(
            policy_network, network_input_creator, env_cls,
            n_envs=NUM_ENVS,
            eval_episodes=EVAL_EPISODES,
            horizon=HORIZON,
            evaluate_inside_distribution=IN_DISTRIBUTION,
            train_tasks=train_tasks,
            test_tasks=test_tasks,
            device=device,
        )

        if USE_WANDB:
            for ep, (r, s, steps) in enumerate(zip(
                results["episode_mean_rewards"],
                results["episode_success_pcts"],
                results["episode_steps"],
            )):
                wandb.log({
                    "episode_mean_reward":        r,
                    "episode_success_percentage": s,
                    "episode_steps":              steps,
                }, step=ep)

            wandb.summary["episode/Mean Rewards"]                  = results["mean_reward"]
            wandb.summary["episode/Std Rewards"]                   = results["std_reward"]
            wandb.summary["episode/Min Rewards"]                   = float(np.min(results["episode_mean_rewards"]))
            wandb.summary["episode/Max Rewards"]                   = float(np.max(results["episode_mean_rewards"]))
            wandb.summary["episode/Mean_steps"]                    = float(np.mean(results["episode_steps"]))
            wandb.summary["episode/percentage_of_successful_envs"] = results["success_rate"]

    if USE_WANDB:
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