import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import gymnasium as gym
from RL2.PolicyNetwork import BasePolicyNetwork
from RL2.ValueNetwork import BaseValueNetwork
import numpy as np
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import wandb
#from pathlib import Path

from .utils import build_optimizers
from .utils import determine_action_type
from  .utils import extract_and_make_tensor
from .utils import determine_action_number

def check_arguments(
        env: gym.Env,
        policy: BasePolicyNetwork,
        value_network: BaseValueNetwork
        ):
    assert isinstance(env, (gym.Env,  AsyncVectorEnv, SyncVectorEnv)), \
    f"Expected env to be gym.Env, SyncVectorEnv, or AsyncVectorEnv, but got {type(env).__name__}"
    assert isinstance(policy, BasePolicyNetwork), f"Expected policy to be AbstractPolicyNetwork, but got {type(policy).__name__}"
    assert isinstance(value_network, BaseValueNetwork), f"Expected value_network to be AbstractValueNetwork, but got {type(value_network).__name__}"

def PPO_training_loop(
        env: gym.Env,
        policy: BasePolicyNetwork,
        value_network: BaseValueNetwork,
        networks_are_recurrent: bool,
        horizon: int,
        clip_epsilon,
        num_epochs,
        mini_batch_size,
        entropy_coeff,
        gradient_max_norm,
        gamma,
        gae_lambda,
        network_input_creator,
        policy_optimizer=None, 
        value_optimizer=None,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_wandb : bool = False,
        ):
    
    check_arguments(env=env, policy=policy, value_network=value_network)
    policy=policy.to(device)
    value_network=value_network.to(device)
    #policy_optimizer, value_optimizer = build_optimizers(policy=policy, value_network=value_network, policy_optimizer_args=policy_optimizer_args, value_optimizer_args=value_optimizer_args)
    action_type = determine_action_type(env)
    obs, info = env.reset()
    trajectories, observation_metrics = run_policy_in_env(policy=policy, env=env, start_obs=obs, horizon=horizon, network_input_creator=network_input_creator)
    obs, actions, rewards, next_obs, terminateds, truncateds, infos, old_log_probs, entropies, network_inputs= extract_and_make_tensor(trajectories, device, action_type)
    advantages, returns = compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, obs, next_obs, gamma=gamma, gae_lambda=gae_lambda, network_input_creator=network_input_creator ,device=device, env=env, next_obs=next_obs)
    #policy_optimizer, value_optimizer = build_optimizers(policy, value_network, policy_optimizer_args, value_optimizer_args)
    training_metrics = PPO_update_networks(policy, value_network, policy_optimizer, value_optimizer, num_epochs, obs, actions, old_log_probs, advantages, returns, networks_are_recurrent,
        action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm, entropies=entropies
        )
    
    overall_metrics = observation_metrics | training_metrics

    for key, value in overall_metrics.items():
        print(f"{key}: {value}")
    
    if use_wandb:
        wandb.log(overall_metrics)   

def run_policy_in_env(
        policy: BasePolicyNetwork,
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
            "entropies": [],
            "network_inputs": []
        }    
    is_vectorized = isinstance(env.unwrapped, gym.vector.VectorEnv) if hasattr(env, 'unwrapped') else False
    
    # --- Initialize dummy (all zero) previous rewards/actions/etc in case the network input creator needs it (as in RL2) ---
    #print(F"start_obs.shape: {start_obs.shape}")
    if is_vectorized:
        batch_size = start_obs.shape[0]
    else:
        batch_size = 1
    
    # Previous action
    if isinstance(env.action_space, gym.spaces.Discrete):
        # One-hot vector of length n for each environment
        prev_actions = torch.zeros(batch_size, env.action_space.n)
    else:  # continuous
        act_dim = determine_action_number(env)
        prev_actions = torch.zeros(batch_size, act_dim)
    # Previous reward
    prev_rewards = torch.zeros(batch_size, 1)

    # Previous done
    prev_dones = torch.ones(batch_size, 1)  # episode start signal
    num_actions = determine_action_number(env)
    

    obs = start_obs
    action_type = determine_action_type(env)
    for time_step in range(horizon):
        network_input = network_input_creator(obs, prev_actions, prev_rewards, prev_dones, action_type, num_actions, device=None)
        actions, log_probs, entropies = policy.sample_probabilistic_action(network_input)
        next_obs, rewards, terminated, truncated, info = env.step(actions)
        trajectories["obs"].append(obs)
        trajectories["action"].append(actions)
        trajectories["reward"].append(rewards)
        trajectories["next_obs"].append(next_obs)
        trajectories["terminated"].append(terminated)
        trajectories["truncated"].append(truncated)
        trajectories["info"].append(info)
        trajectories["log_prob"].append(log_probs)
        trajectories["entropies"].append(entropies)
        # If T dimension exists and is 1, remove it; otherwise keep as-is
        if network_input.ndim == 3 and network_input.shape[1] == 1:
            trajectories["network_inputs"].append(network_input[:, 0, :])  # [N, D]
        else:
            trajectories["network_inputs"].append(network_input)  # [N, D] or [N, T, D]

        # Check for pre horizon end
        if is_vectorized:
            if np.all(terminated) or np.all(truncated):
                break
        else:
            if terminated or truncated:
                break
        # for next time_step:
        obs = next_obs
        prev_actions = actions
        prev_rewards = rewards
        prev_dones = terminated | truncated
    

    # Logging observation metrics 
    overall_rewards = np.stack(trajectories["reward"])

    # Reshaping in order to make per-environment returns possible
    if overall_rewards.ndim == 1:
            overall_rewards = overall_rewards[:, None]

    # Calculate per-environment episode returns
    episode_returns = overall_rewards.sum(axis=0)  # Shape: (n_envs,)

    mean_return = episode_returns.mean()
    max_return = episode_returns.max()
    min_return = episode_returns.min()
    std_return = episode_returns.std()

    observation_metrics = {
        "Mean Return": mean_return,
        "Max Return": max_return,
        "Min Return": min_return,
        "Std Return": std_return
    }
    
    return trajectories, observation_metrics

# print(F"gae.shape: {gae.shape}")
    # print(F"values.shape: {values.shape}")
    # print(F"next_values.shape: {next_values.shape}")
    # print(F"rewards.shape: {rewards.shape}")
    # print(F"dones.shape: {dones.shape}")
    # print(F"advantages.shape (when they are only zero): {advantages.shape}")

def compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, obs, actions, next_obs, gamma, gae_lambda, network_input_creator, env, device):
    N, T, _ = rewards.shape
    dones = terminateds | truncateds  # [N, T, 1]

    # Reset hidden state if value network is recurrent
    if hasattr(value_network, "reset_hidden_state"):
        value_network.reset_hidden_state(batch_size=N, device=device)
    action_type = determine_action_type(env)
    num_actions = determine_action_number(env)
    value_inputs = network_input_creator(next_obs, actions, rewards, dones, action_type, num_actions, device)
    # next_obs, prev_action, prev_reward, prev_done, action_type, num_actions, device=None
    # needs grad
    values = value_network(value_inputs).squeeze(-1)
    if values.ndim == 1:
        values = values.unsqueeze(0)      # [T] -> [1, T]
    next_values = torch.zeros_like(values)  # [N, T, F]
    # Shift values by 1 along time axis
    next_values = torch.zeros_like(values)  # [N, T]
    next_values = torch.zeros_like(values)  # [N, T]
    next_values[:, :-1] = values[:, 1:]     # shift by 1 in time
    next_values[:, -1] = values[:, -1]      # fallback for last step
    advantages = torch.zeros_like(values, device=device)
    gae = torch.zeros(N, device=device)   # scalar per environment
    #print(F"rewards.shape (after reshape): {rewards.shape}")
    # Make sure rewards is [N, T] scalar
    rewards = rewards.squeeze(-1)        # [N, T] if it was [N, T, 1]
    dones = dones.squeeze(-1)            # [N, T] if it was [N, T, 1]

    advantages = torch.zeros_like(values)  # [N, T]

    for t in reversed(range(T)):
        mask = 1.0 - dones[:, t].float()    
        delta = rewards[:, t] + gamma * next_values[:, t] * mask - values[:, t]  # [N]
        gae = delta + gamma * gae_lambda * mask * gae  # [N]
        advantages[:, t] = gae             # assign [N] to [N, T] column
    
    returns = advantages + values
    
    returns = returns.detach().unsqueeze(-1)
    advantages = advantages.detach().unsqueeze(-1)
    #print(F"advantages.shape : {advantages.shape}")
    #print(F"returns.shape: {returns.shape}")

    return advantages, returns

def PPO_update_networks(
        policy: BasePolicyNetwork, 
        value_network: BaseValueNetwork, 
        policy_optimizer: torch.optim.Optimizer, 
        value_optimizer: torch.optim.Optimizer, 
        num_epochs, 
        obs, 
        actions, 
        old_log_probs, 
        advantages, 
        returns,
        entropies,
        networks_are_recurrent: bool,
        action_type: str,
        clip_epsilon: float,
        mini_batch_size: int,
        entropy_coeff: float,
        gradient_max_norm: float
        ):
    
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    value_loss_function = nn.MSELoss() 
    ## Distinguish recurrent vs. Feedforward Networks for shape preprocessing
    N, T, D = obs.shape
    if not networks_are_recurrent:
        obs = obs.reshape(N*T, D)
        if action_type == "continuous":
            actions = actions.reshape(N*T, actions.shape[-1])
            entropies = entropies.sum(dim=-1)
        else:  # discrete
            actions = actions.reshape(N*T)
        entropies = entropies.reshape(N*T, 1)
        old_log_probs = old_log_probs.reshape(N*T)
        advantages = advantages.reshape(N*T, 1)  # preserve last dim
        returns = returns.reshape(N*T, 1)        # preserve last dim    
        num_samples = N*T
    else:
        num_samples = N

    policy_ratios = []
    entropy_losses = []
    policy_losses = []
    value_losses = []
    kl_divs = []
    #print(F"What PPO thinks:\n num_envs:{N}\n horizon: {T}\n obs_dim: {D}")
    for epoch in range(num_epochs):
        indices = torch.randperm(num_samples)
        for current_index in range(0, num_samples, mini_batch_size):
            idx = indices[current_index:min(current_index + mini_batch_size, num_samples)]
            # if (current_index == 0 and epoch == 0):
            #     print(F"returns has type: {type(returns)}")
            #     print(F"returns shape: {returns.shape}")
            #     print(F"actions_batch.shape: {actions.shape}")
            #     print(F"old_log_probs_batch: {old_log_probs.shape}")
            #     print(F"advantages_batch: {advantages.shape}")
            obs_batch = obs[idx]
            actions_batch = actions[idx]
            old_log_probs_batch = old_log_probs[idx]
            returns_batch = returns[idx]
            advantages_batch = advantages[idx]

            if (old_log_probs_batch.ndim == 3):
                old_log_probs_batch = old_log_probs_batch.squeeze(-1)
            if (advantages_batch.ndim == 3):
                advantages_batch = advantages_batch.squeeze(-1)
            
            
            if networks_are_recurrent:
                policy.reset_hidden_state(batch_size=num_samples, device=obs.device)
                value_network.reset_hidden_state(batch_size=num_samples, device=obs.device)
            # -- For the policy --
            # Note: Old entropies shouldnt be used because starting from the second iteration they are not accurate anymore
            new_log_probs_batch = policy.get_log_prob(obs_batch, actions_batch)
            #print(F"new_log_probs_batch: {new_log_probs_batch.shape}")
            ratios = torch.exp(new_log_probs_batch - old_log_probs_batch)
            unclippeds = ratios * advantages_batch
            clippeds = torch.clamp(ratios, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_batch
            pure_objectives = torch.min(unclippeds, clippeds)
            # entropy loss term for exploration
            if action_type == "continuous":
                new_entropies_batch = new_entropies_batch.sum(dim=-1)
            entropy_loss = new_entropies_batch.mean()
            # compute loss ('-' because we maximize)
            policy_loss = -pure_objectives.mean() - (entropy_coeff * entropy_loss)
            policy_optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=gradient_max_norm)
            policy_optimizer.step()
            # -- For the value_network --
            value_preds = value_network(obs_batch)
            if returns_batch.ndim == 3 and returns_batch.shape[-1] == 1:
                returns_batch = returns_batch.squeeze(-1)  # shape -> (N, T)
            if returns_batch.ndim == 2 and returns_batch.shape[0] == 1:
                returns_batch = returns_batch.squeeze(0)  # shape -> (T)
            # if (current_index == 0 and epoch == 0):
            #     print(F"shape of value_preds: {value_preds.shape}")
            #     print(F"shape of returns_batch: {returns_batch.shape}")
            #     print(f"value_preds requires grad? {value_preds.requires_grad}")
            #     print(f"returns_batch requires grad? {returns_batch.requires_grad}")
            value_loss = value_loss_function(value_preds, returns_batch)
            value_optimizer.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                value_network.parameters(),
                max_norm=gradient_max_norm
            )
            value_optimizer.step()

            # Storing values for logging
            kl_div = (old_log_probs_batch - new_log_probs_batch).mean().item()
            kl_divs.append(kl_div)
            policy_ratios.append(ratios.mean().item())
            entropy_losses.append(entropy_loss.item())
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())

    training_metrics = {
        "Policy Loss": np.mean(policy_losses),
        "Value Loss": np.mean(value_losses),
        "Entropy": np.mean(entropy_losses),
        "Approx KL Divergence": np.mean(kl_divs)
    }

    return training_metrics




    