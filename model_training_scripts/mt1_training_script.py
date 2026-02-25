import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import gymnasium as gym
from RL2.PPO import PPO_training_loop
from RL2.ValueNetwork import EncoderGRUValueNetwork
from RL2.PolicyNetwork import EncoderGRUPolicyNetwork
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import torch
import torch.nn as nn
import wandb
import numpy as np
import time
from pathlib import Path
import metaworld
import random

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#######################################
##           ENV CREATION            ##
#######################################

# Use MT1 for domain randomization with multiple task variations
mt1 = metaworld.MT1('pick-place-v3')  

# Get the task and environment class
task_name = 'pick-place-v3'
env_cls = mt1.train_classes[task_name]
all_tasks = [task for task in mt1.train_tasks]

print(f"Training on task: {task_name}")
print(f"Total task variations available: {len(all_tasks)}")

#######################################
##        TRAIN / TEST SPLIT         ##
#######################################

NUM_TEST_TASKS = 10  # Hold out at least 10 tasks for testing

# Shuffle once with a fixed seed for reproducibility
rng = random.Random(42)
shuffled_tasks = all_tasks.copy()
rng.shuffle(shuffled_tasks)

test_tasks  = shuffled_tasks[:NUM_TEST_TASKS]   # Never seen during training
train_tasks = shuffled_tasks[NUM_TEST_TASKS:]   # Used only for training

print(f"Train task variations : {len(train_tasks)}")
print(f"Test  task variations : {len(test_tasks)}  (held out)")

# Sanity check – make sure there is zero overlap
assert set(map(id, train_tasks)).isdisjoint(set(map(id, test_tasks))), \
    "Overlap detected between train and test tasks!"

#######################################
##        VECTORISED ENVS            ##
#######################################

n_envs = 60

def make_env():
    """Factory function: samples only from TRAIN tasks."""
    env = env_cls()
    task = rng.choice(train_tasks)
    env.set_task(task)
    return env

envs = AsyncVectorEnv([make_env for _ in range(n_envs)])

# Dimension probe
single_env = env_cls()
single_env.set_task(train_tasks[0])
obs_space = single_env.observation_space
act_space = single_env.action_space

in_features  = obs_space.n if isinstance(obs_space, gym.spaces.Discrete) else obs_space.shape[0]
out_features = act_space.n if isinstance(act_space, gym.spaces.Discrete) else act_space.shape[0]

print(f"Observation dim: {in_features}")
print(f"Action dim: {out_features}")

#######################################
##     HYPERPARAMETER DEFINITION     ##
#######################################

hidden_size     = 256
num_layers      = 2
val_hidden_size = 256
val_num_layers  = 2

gamma              = 0.995
gae_lambda         = 0.99
horizon            = 500
iterations         = 400
clip_epsilon       = 0.2
entropy_coeff      = 0.005
gradient_max_norm  = 0.5
tbptt_chunk_size   = 100

policy_optimizer_args = {"lr": 5e-4, "weight_decay": 0.0, "betas": (0.9, 0.999)}
value_optimizer_args  = {"lr": 5e-4, "weight_decay": 0.0, "betas": (0.9, 0.999)}

num_epochs      = 10
mini_batch_size = 20

#######################################
##         NETWORK CREATION          ##
#######################################

meta_inputs_dims = out_features + 2

# Create encoders for policy and value networks
policy_encoder = nn.Sequential(
    nn.Linear(in_features, 256), 
    nn.ReLU(),
    nn.Linear(256, 256),
    nn.ReLU()
    ) 

value_net_encoder = nn.Sequential(
    nn.Linear(in_features, 256), 
    nn.ReLU(),
    nn.Linear(256, 256),
    nn.ReLU()
    ) 

# Create GRU module for policy
policy_gru = nn.GRU(
    input_size= 256,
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
    input_size= 256,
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
        project="metaworld-ppo-rnn-mt1",
        name=f"ppo-mt1-{task_name}",
        config={
            "gamma": gamma, "gae_lambda": gae_lambda,
            "horizon": horizon, "iterations": iterations, "n_envs": n_envs,
            "num_train_task_variations": len(train_tasks),
            "num_test_task_variations": len(test_tasks),
            "learning_rate": policy_optimizer_args["lr"],
            "mini_batch_size": mini_batch_size, "optimization_epochs": num_epochs,
            "policy_hidden_size": hidden_size, "policy_num_layers": num_layers,
            "policy_network_type": "GRU",
            "value_hidden_size": val_hidden_size, "value_num_layers": val_num_layers,
            "value_network_type": "GRU",
            "env_name": task_name, "training_mode": "MT1-DomainRandomization",
            "clip_epsilon": clip_epsilon, "entropy_coeff": entropy_coeff,
            "gradient_max_norm": gradient_max_norm,
        },
        tags=["PPO", "MetaWorld", "MT1", "DomainRandomization", "pick-place"],
        notes=(f"MT1 PPO training with domain randomization on {task_name}. "
               f"{len(train_tasks)} train / {len(test_tasks)} test task variations.")
    )

#######################################
#  NETWORK INPUT CREATOR DEFINITION   #
#######################################

def simple_network_input_creator(obs, prev_actions, prev_rewards, prev_dones,
                                  action_type, num_actions, device=None):
    return obs

#######################################
##          TRAINING LOOP            ##
#######################################

print("\n=== Starting Training ===")
print(f"Task: {task_name}")
print(f"Training mode: MT1 (Domain Randomization)")
print(f"Train task variations : {len(train_tasks)}")
print(f"Test  task variations : {len(test_tasks)}  (held out)")
print(f"Number of environments: {n_envs}")
print(f"Horizon: {horizon}  |  Total iterations: {iterations}")
print("=" * 50)

try:
    PPO_training_loop(
        env=envs,
        policy=policy_network,
        value_network=value_network,
        networks_are_recurrent=True,
        horizon=horizon,
        clip_epsilon=clip_epsilon,
        num_epochs=num_epochs,
        mini_batch_size=mini_batch_size,
        entropy_coeff=entropy_coeff,
        gradient_max_norm=gradient_max_norm,
        gamma=gamma,
        gae_lambda=gae_lambda,
        tbptt_chunk_size=tbptt_chunk_size,
        network_input_creator=simple_network_input_creator,
        policy_optimizer_args=policy_optimizer_args,
        value_optimizer_args=value_optimizer_args,
        device=device,
        use_wandb=use_wandb,
        iterations=iterations
    )

except KeyboardInterrupt:
    print("\nTraining interrupted by user")
finally:
    if use_wandb:
        wandb.finish()

    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    directory = Path(f"models/metaworld_mt1_{timestamp}")
    directory.mkdir(parents=True, exist_ok=True)

    model_name      = f'metaworld_mt1_{task_name}_ppo'
    policy_name     = f'{model_name}_policy.pth'
    value_net_name  = f'{model_name}_value_function.pth'

    torch.save(policy_network.state_dict(), directory / policy_name)
    torch.save(value_network.state_dict(),  directory / value_net_name)
    print(f"\nModels saved to: {directory}")
    print("Training completed")

single_env.close()

#######################################
##          EVALUATION LOOP          ##
##   (uses ONLY held-out test tasks) ##
#######################################

print("\n=== Starting Evaluation (held-out test tasks) ===")
policy_network.eval()

eval_episodes_per_task = 3
# Evaluate on ALL held-out test tasks (at minimum NUM_TEST_TASKS = 10)
num_tasks_to_eval = len(test_tasks)

all_rewards   = []
all_successes = []

for task_idx, task in enumerate(test_tasks):
    print(f"\nEvaluating on test task {task_idx + 1}/{num_tasks_to_eval}")

    render_env = env_cls(render_mode="human")
    render_env.set_task(task)   # <-- always a held-out task

    task_rewards   = []
    task_successes = []

    for episode in range(eval_episodes_per_task):
        obs, _ = render_env.reset()
        episode_reward  = 0
        episode_success = False
        done            = False

        policy_network.reset_hidden_state(batch_size=1, device=device)

        step_count = 0
        while not done and step_count < horizon:
            obs_tensor = torch.from_numpy(obs).float().to(device)

            with torch.no_grad():
                action = policy_network.get_deterministic_argmax_action(obs_tensor)

            next_obs, reward, terminated, truncated, info = render_env.step(action)
            episode_reward += reward

            if 'success' in info:
                episode_success = episode_success or info['success']

            done = terminated or truncated
            step_count += 1

            if not done:
                obs = next_obs

            render_env.render()

        task_rewards.append(episode_reward)
        task_successes.append(episode_success)
        print(f"  Episode {episode + 1}/{eval_episodes_per_task} – "
              f"Reward: {episode_reward:.2f}, Success: {episode_success}, Steps: {step_count}")

    all_rewards.extend(task_rewards)
    all_successes.extend(task_successes)

    print(f"Test task {task_idx + 1} – "
          f"Mean Reward: {np.mean(task_rewards):.2f}, "
          f"Success Rate: {np.mean(task_successes):.2%}")
    render_env.close()

print(f"\n=== Overall Evaluation Results ({num_tasks_to_eval} held-out test tasks) ===")
print(f"Mean Reward  : {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
print(f"Min Reward   : {np.min(all_rewards):.2f}")
print(f"Max Reward   : {np.max(all_rewards):.2f}")
print(f"Success Rate : {np.mean(all_successes):.2%}")