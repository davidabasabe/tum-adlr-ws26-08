import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from .AbstractPolicyNetwork import AbstractPolicyNetwork
from .FeedForwardPolicyNetwork import FeedForwardPolicyNetwork 
from .RecurrentPolicyNetwork import RecurrentPolicyNetwork
from .AbstractValueNetwork import AbstractValueNetwork
from .FeedForwardValueNetwork import FeedForwardValueNetwork
from .RecurrentValueNetwork import RecurrentValueNetwork
import numpy as np
from pathlib import Path
import time
import os
import wandb

def PPO_training_loop(
        env: gym.Env,
        policy: AbstractPolicyNetwork,
        value_network: AbstractValueNetwork,
        policy_optimizer_args=None, 
        value_optimizer_args=None,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ):
    check_arguments(
        env=env, 
        policy=policy, 
        value_network=value_network
        )
    policy=policy.to(device)
    value_network=value_network.to(device)
    policy_optimizer, value_optimizer = build_optimizers(
        policy=policy, 
        value_network=value_network, 
        policy_optimizer_args=policy_optimizer_args, 
        value_optimizer_args=value_optimizer_args
        )
    if hasattr(env, "single_observation_space"):
        obs_space =env.single_observation_space
    else:
        obs_space = env.observation_space
    if hasattr(env, "single_action_space"):
        act_space = env.single_action_space
    else:
        act_space = env.action_space
    do_wandb_stuff()
    
def PPO_network_input_creator( trajectories, obs):
    return obs   

def run_policy_in_env(
        policy: AbstractPolicyNetwork,
        env: gym.Env,
        horizon: int,
        start_obs,
        network_input_creator):
    trajectories = {
            "obs": [],
            "reward": [],
            "action": [],
            "next_obs": [],
            "terminated": [],
            "truncated": [],
            "info": [],
            "log_prob": [],
            "entropies": []
        }    
    is_vectorized = isinstance(env.unwrapped, gym.vector.VectorEnv) if hasattr(env, 'unwrapped') else False
    obs = start_obs
    for time_step in range(horizon):
        network_input = network_input_creator(trajectories, obs)
        actions, log_probs, entropies = policy.sample_probabilistic_action(network_input)
        next_obs, reward, terminated, truncated, info = env.step(actions)
        trajectories["obs"].append(obs)
        trajectories["action"].append(actions)
        trajectories["reward"].append(reward)
        trajectories["next_obs"].append(next_obs)
        trajectories["terminated"].append(terminated)
        trajectories["truncated"].append(truncated)
        trajectories["info"].append(info)
        trajectories["log_prob"].append(log_probs)
        trajectories["entropies"].append(entropies)

        # Check for pre horizon end
        if is_vectorized:
            if np.all(terminated) or np.all(truncated):
                break
        else:
            if terminated or truncated:
                break
        obs = next_obs
    
    return trajectories

def compute_advantages_and_returns(value_network, trajectories, gamma, gae_lambda, device):
    rewards = torch.as_tensor(np.array(trajectories["reward"]),device=device,dtype=torch.float32)
    terminated = torch.as_tensor(np.array(trajectories["terminated"]),device=device,dtype=torch.bool)
    truncated = torch.as_tensor(np.array(trajectories["truncated"]),device=device,dtype=torch.bool)

    dones = terminated | truncated
    ##
    obs = torch.as_tensor(np.array(trajectories["obs"]), device=device, dtype=torch.float32)
    if hasattr(value_network, "reset_hidden_state"):
        value_network.reset_hidden_state(batch_size=obs.shape[0], device=device)
    ##
    # Compute values
    with torch.no_grad():
        values = value_network(obs)
        next_values = value_network(torch.as_tensor(
            np.array(trajectories["next_obs"]),
            device=device,
            dtype=torch.float32
        ))

    advantages = torch.zeros_like(rewards, device=device)
    gae = torch.zeros(rewards.shape[1:], device=device) if rewards.ndim > 1 else torch.tensor(0.0, device=device)

    for t in reversed(range(len(rewards))):
        mask = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_values[t] * mask - values[t]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t] = gae

    returns = advantages + values

    return advantages, returns

def do_wandb_stuff():
    pass

def build_optimizers(policy, value_network, 
                     policy_optimizer_args, value_optimizer_args,
                     default_optimizer_cls=torch.optim.Adam):
    default_args = {"lr": 3e-4, "weight_decay": 0.0, "betas": (0.9, 0.999)}
    # Merge user args with defaults
    policy_args = default_args.copy()
    if policy_optimizer_args:
        policy_args.update(policy_optimizer_args)
    value_args = default_args.copy()
    if value_optimizer_args:
        value_args.update(value_optimizer_args)
    policy_optimizer = default_optimizer_cls(policy.parameters(), **policy_args)
    value_optimizer = default_optimizer_cls(value_network.parameters(), **value_args)
    return policy_optimizer, value_optimizer

def check_arguments(
        env: gym.Env,
        policy: AbstractPolicyNetwork,
        value_network: AbstractValueNetwork
        ):
    assert isinstance(env, gym.Env), f"Expected env to be gym.Env, but got {type(env).__name__}"
    assert isinstance(policy, AbstractPolicyNetwork), f"Expected policy to be AbstractPolicyNetwork, but got {type(policy).__name__}"
    assert isinstance(value_network, AbstractValueNetwork), f"Expected value_network to be AbstractValueNetwork, but got {type(value_network).__name__}"
    