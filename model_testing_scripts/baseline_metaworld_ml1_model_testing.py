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
from RL2.eval_utils import evaluate_rendered, evaluate_batched

# ===========================================================================
#  FLAGS  —  change these to control evaluation behaviour
# ===========================================================================

RENDER          = True    # True → rendered single env | False → batched (no render)
IN_DISTRIBUTION = True    # True → train tasks         | False → OOD test tasks
USE_WANDB       = False   # True → log to W&B

# Pick whichever input creator matches how this model was trained
# Network input creator for feedforward networks (no recurrence)
def simple_network_input_creator(obs, prev_actions, prev_rewards, prev_dones, 
                                  action_type, num_actions, device=None):
    """
    For feedforward networks, we just return the observation as-is.
    The network's forward_preprocess will handle shape conversions.
    """
    # Just return the raw observation - let the network handle preprocessing
    # This ensures we don't double-preprocess
    return obs

network_input_creator = simple_network_input_creator

# Eval settings
EVAL_EPISODES = 20    # episodes when RENDER=False
HORIZON       = 500

MODEL_PATH = "models/metaworld_baseline_latest_best_for_comparison/metaworld_pick-place-v3_ppo_policy.pth"
TASK_NAME  = "pick-place-v3"

# ===========================================================================
#  DEVICE & METAWORLD SETUP
# ===========================================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

ml1         = metaworld.ML1(TASK_NAME)
env_cls     = ml1.train_classes[TASK_NAME]
train_tasks = list(ml1.train_tasks)
test_tasks  = list(ml1.test_tasks)
print(f"Task: {TASK_NAME}  |  train={len(train_tasks)}  test={len(test_tasks)}")

# ===========================================================================
#  NETWORK SETUP
# ===========================================================================

_tmp_env  = env_cls()
_tmp_env.set_task(train_tasks[0])
obs_space = _tmp_env.observation_space
act_space = _tmp_env.action_space
_tmp_env.close()

in_features  = obs_space.shape[0] if not isinstance(obs_space, gym.spaces.Discrete) else obs_space.n
out_features = act_space.shape[0] if not isinstance(act_space, gym.spaces.Discrete) else act_space.n
print(f"Observation dim: {in_features}  |  Action dim: {out_features}")

policy_gru = nn.GRU(input_size=in_features, hidden_size=256, num_layers=2, batch_first=True)
policy_network = GRUPolicyNetwork(action_space=act_space, gru_net=policy_gru)
policy_network.load_state_dict(torch.load(MODEL_PATH, map_location=device))
policy_network.to(device)
print(f"Loaded model: {MODEL_PATH}")

# ===========================================================================
#  W&B INIT
# ===========================================================================

dist_label = "in_dist" if IN_DISTRIBUTION else "ood"
mode_label = "rendered" if RENDER else "batched"

if USE_WANDB:
    wandb.init(
        project="metaworld-rl2-evaluation",
        name=f"eval_{TASK_NAME}_{dist_label}_{mode_label}",
        config={
            "render":          RENDER,
            "in_distribution": IN_DISTRIBUTION,
            "eval_episodes":   EVAL_EPISODES,
            "horizon":         HORIZON,
            "model_path":      MODEL_PATH,
            "task_name":       TASK_NAME,
        }
    )

# ===========================================================================
#  EVALUATION
# ===========================================================================

try:
    if RENDER:
        task = (train_tasks if IN_DISTRIBUTION else test_tasks)[0]
        env  = env_cls(render_mode="human")
        env.set_task(task)

        try:
            results = evaluate_rendered(
                policy_network, env, network_input_creator,
                eval_episodes=EVAL_EPISODES,
                horizon=HORIZON,
                device=device,
            )
        finally:
            env.close()

    else:
        task_specs = [
            TaskSpec(env_ctor=env_cls, kwargs={}, task=t, weight=1.0)
            for t in train_tasks
        ]
        task_factory = TaskFactory(task_specs=task_specs, num_envs=1)

        results = evaluate_batched(
            policy_network, network_input_creator,
            eval_episodes=EVAL_EPISODES,
            horizon=HORIZON,
            evaluate_inside_distribution=IN_DISTRIBUTION,
            train_tasks=train_tasks,
            test_tasks=test_tasks,
            env_cls=env_cls,
            task_factory=task_factory,
            device=device,
        )

    if USE_WANDB:
        for ep, (r, s, steps) in enumerate(zip(
            results["episode_rewards"],
            results["episode_success_pcts"],
            results["episode_steps"],
        )):
            wandb.log({
                "episode_reward":             r,
                "episode_success_percentage": s,
                "episode_steps":              steps,
            }, step=ep)

        wandb.summary["overall_mean_reward"]  = results["mean_reward"]
        wandb.summary["overall_std_reward"]   = results["std_reward"]
        wandb.summary["min_reward"]           = float(np.min(results["episode_rewards"]))
        wandb.summary["max_reward"]           = float(np.max(results["episode_rewards"]))
        wandb.summary["mean_steps"]           = float(np.mean(results["episode_steps"]))
        wandb.summary["overall_success_rate"] = results["success_rate"]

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