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
from RL2.TaskFactory import TaskSpec, TaskFactory
from RL2.PolicyNetwork import EncoderGRUPolicyNetwork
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
EVAL_TRIALS        = 3    # number of trials (one randomly sampled task each)
EPISODES_PER_TRIAL = 3    # episodes per trial (hidden state persists within trial)
HORIZON            = 300
N_ENVS             = 30   # parallel envs (RENDER=False only)

MODEL_PATH = "models/metaworld_rl2_encoder_no_rew_norm_ml1/metaworld_pick-place-v3_rl2_policy.pth"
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

eval_tasks = train_tasks if IN_DISTRIBUTION else test_tasks
dist_label = "in_dist" if IN_DISTRIBUTION else "ood"
mode_label = "rendered" if RENDER else "batched"

# ===========================================================================
#  NETWORK SETUP  —  must match training architecture exactly
# ===========================================================================

_tmp_env  = env_cls()
_tmp_env.set_task(train_tasks[0])
obs_space = _tmp_env.observation_space
act_space = _tmp_env.action_space
_tmp_env.close()

in_features  = obs_space.shape[0] if not isinstance(obs_space, gym.spaces.Discrete) else obs_space.n
out_features = act_space.shape[0] if not isinstance(act_space, gym.spaces.Discrete) else act_space.n
print(f"Observation dim: {in_features}  |  Action dim: {out_features}")

meta_input_dims = out_features + 2   # prev_action + prev_reward + prev_done

policy_encoder = nn.Sequential(
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Linear(256, 250),
    nn.ReLU(),
)
policy_gru = nn.GRU(
    input_size=250 + meta_input_dims,
    hidden_size=256,
    num_layers=2,
    batch_first=True,
)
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
        name=f"eval_{TASK_NAME}_{dist_label}_{mode_label}",
        config={
            "render":             RENDER,
            "in_distribution":    IN_DISTRIBUTION,
            "eval_trials":        EVAL_TRIALS,
            "episodes_per_trial": EPISODES_PER_TRIAL,
            "horizon":            HORIZON,
            "n_envs":             1 if RENDER else N_ENVS,
            "model_path":         MODEL_PATH,
            "task_name":          TASK_NAME,
        }
    )

# ===========================================================================
#  EVALUATION
# ===========================================================================

try:
    if RENDER:
        results = evaluate_rendered_rl2(
            policy_network, env_cls, eval_tasks, network_input_creator,
            eval_trials=EVAL_TRIALS,
            episodes_per_trial=EPISODES_PER_TRIAL,
            horizon=HORIZON,
            device=device,
        )
    else:
        task_specs = [
            TaskSpec(env_ctor=env_cls, kwargs={}, task=t, weight=1.0)
            for t in eval_tasks
        ]
        task_factory = TaskFactory(task_specs=task_specs, num_envs=N_ENVS)

        results = evaluate_batched_rl2(
            policy_network, network_input_creator, task_factory,
            eval_trials=EVAL_TRIALS,
            episodes_per_trial=EPISODES_PER_TRIAL,
            horizon=HORIZON,
            n_envs=N_ENVS,
            device=device,
        )

    if USE_WANDB:
        # Per-episode log with global step counter and trial context
        global_episode = 0
        for trial_idx, (t_rewards, t_successes) in enumerate(zip(
            results["all_trial_rewards"],
            results["all_trial_success_pcts"],
        )):
            for ep_idx, (r, s) in enumerate(zip(t_rewards, t_successes)):
                wandb.log({
                    "episode_reward":             r,
                    "episode_success_percentage": s,
                    "episode_steps":              results["all_episode_steps"][global_episode],
                    "trial_number":               trial_idx + 1,
                    "episode_in_trial":           ep_idx + 1,
                }, step=global_episode)
                global_episode += 1

        wandb.summary["overall_mean_reward"]  = results["mean_reward"]
        wandb.summary["overall_std_reward"]   = results["std_reward"]
        wandb.summary["min_reward"]           = float(np.min(results["all_episode_rewards"]))
        wandb.summary["max_reward"]           = float(np.max(results["all_episode_rewards"]))
        wandb.summary["mean_steps"]           = float(np.mean(results["all_episode_steps"]))
        wandb.summary["overall_success_rate"] = results["success_rate"]

        summary_data = []
        for i, (t_rewards, t_successes) in enumerate(zip(
            results["all_trial_rewards"],
            results["all_trial_success_pcts"],
        )):
            summary_data.append([
                i + 1,
                float(np.mean(t_rewards)),
                float(np.std(t_rewards)),
                float(np.mean(t_successes)),
            ])
        wandb.log({"trial_summary": wandb.Table(
            columns=["Trial", "Mean Reward", "Std Reward", "Success Rate (%)"],
            data=summary_data,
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