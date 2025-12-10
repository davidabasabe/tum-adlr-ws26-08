# import mujoco
import gymnasium as gym
import metaworld
from gymnasium.vector import SyncVectorEnv

import sys
import os
# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from RL2.PolicyNetwork import PolicyNetwork
from RL2.ValueNetwork import ValueNetwork
from RL2.PPO_Implementation import PPO
import torch
import torch.nn as nn
import torch.nn.functional as F


# Test 1
# create the environment

# --- Setup ML1 benchmark ---
ml1 = metaworld.ML1('pick-place-v3')
env = ml1.train_classes['pick-place-v3'](render_mode=None)
# Pick a task and set it
task = ml1.train_tasks[0]
env.set_task(task)
# Wrap with TimeLimit AFTER creating the env
env = gym.wrappers.TimeLimit(env, max_episode_steps=20)
obs, info = env.reset()




# create the policy network
observation_space = env.observation_space
obs_dim = observation_space.shape[0]
##print("obs_dim:")
##print(obs_dim)
action_space = env.action_space
action_dim = action_space.shape[0]
##print("action dim:")
##print(action_dim)
##print(action_space)

hidden_dim = 32
hidden_layers = [
    nn.Linear(obs_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, hidden_dim)
]

policy = PolicyNetwork(
    observation_space=observation_space,
    action_space=action_space,
    hidden_layers=hidden_layers
)

action, logprob = policy.sample_probabilistic_action(obs)
###print("action:")
##print(action)
observation, reward, terminated, truncated, info = env.step(action)


# create Value Network
v_hidden_layers = [
    nn.Linear(obs_dim, hidden_dim),
    nn.ReLU(),
    nn.Linear(hidden_dim, hidden_dim)
]
Value_function = ValueNetwork(observation_space=observation_space, hidden_layers=v_hidden_layers)
#print("Value Network Initializaion worked")

value = Value_function.forward(obs)
#print("first received value:")
#print(value)

# instantiate PPO
iterations = 100
horizon = 10
optimizer_args = {}
learner = PPO(env, policy, Value_function, optimizer_args)
##print("PPO intialization worked")

trajectories, log_probs = learner.run_policy_in_env(horizon)
#print("PPO.run_policy_in_env_worked")
#print(trajectories)

gamma = 0.8
gae_lambda = 0.9
advantages = learner.advantage_estimates(trajectories, gamma, gae_lambda)
print("computing advantages estimates worked. Advantages are: "+str(advantages))

learner.update_policy(trajectories, advantages, log_probs)
print("update policy worked")

