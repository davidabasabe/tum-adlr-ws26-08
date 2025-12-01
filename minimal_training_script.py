import gymnasium as gym
from PPO_Implementation import PPO
from ValueNetwork import ValueNetwork
from PolicyNetwork import PolicyNetwork
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import torch
import torch.nn as nn

#envs = gym.make("LunarLander-v3", render_mode="human")
n_envs = 30
envs = AsyncVectorEnv([lambda: gym.make("LunarLander-v3") for _ in range(n_envs)])

#obs_space = envs.observation_space
#act_space = envs.action_space
obs_space = envs.single_observation_space
act_space = envs.single_action_space

if isinstance(obs_space, gym.spaces.Discrete):
    in_features = obs_space.n
else:
    in_features = obs_space.shape[0]

if isinstance(act_space, gym.spaces.Discrete):  
    out_features = act_space.n
else: 
    out_features = act_space.shape[0]

num_hidden = 256

policy_hidden_one = nn.Linear(in_features, num_hidden)
policy_relu = nn.ReLU()
policy_hidden_two = nn.Linear(num_hidden, num_hidden)
policy_relu_two = nn.ReLU()
policy_hidden_layers = [policy_hidden_one, policy_relu, policy_hidden_two, policy_relu_two]
policy_network = PolicyNetwork(obs_space, act_space, policy_hidden_layers)

value_hidden_one = nn.Linear(in_features, num_hidden)
value_relu = nn.ReLU()
value_hidden_two = nn.Linear(num_hidden, num_hidden)
value_relu_two = nn.ReLU()
value_hidden_layers = [value_hidden_one, value_relu, value_hidden_two, value_relu_two]
value_network = ValueNetwork(obs_space, value_hidden_layers)

optimizer_args = {"epochs": 20,
                  "mini_batch_size": 32,
                  "adam_stepsize": 3e-4
                  }

#ppo_test = PPO(envs, policy_network, value_network, optimizer_args)
ppo_test = PPO(env=envs, optimizer_args=optimizer_args)

gamma = 0.99
gae_lambda = 0.95
horizon = 500
iterations = 10

#ppo_test.set_mode("train")
#ppo_test.train(gamma, gae_lambda, horizon, iterations)
ppo_test.load_minimal_model("2025-12-01_17-53-05")
ppo_test.set_mode("deploy")

#ppo_test.save_minimal_model()

render_env = gym.make("LunarLander-v3", render_mode="human")
obs, _ = render_env.reset()
while True:
    #action = ppo_test.policy.sample_probabilistic_action([obs])
    action = ppo_test.policy.get_deterministic_argmax_action([obs])
    #action = ppo_test.policy.get_deterministic_argmax_action(obs)
    #action = ppo_test.policy.sample_probabilistic_action(obs)
    #next_obs, reward, terminated, truncated, info = render_env.step(action[0][0]) # For vec envs
    next_obs, reward, terminated, truncated, info = render_env.step(action.item()) # For single envs
    #next_obs, reward, terminated, truncated, info = render_env.step(action)
    done = terminated | truncated
    if done:
        obs, info = render_env.reset()
    render_env.render()