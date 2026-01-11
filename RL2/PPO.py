import torch
import torch.nn as nn
import gymnasium as gym
from .AbstractPolicyNetwork import AbstractPolicyNetwork
from .AbstractValueNetwork import AbstractValueNetwork
import numpy as np
from pathlib import Path
from .utils import check_arguments
from .utils import build_optimizers
from .utils import determine_action_type
from .utils import do_wandb_stuff
from  .utils import extract_and_make_tensor

def PPO_training_loop(
        env: gym.Env,
        policy: AbstractPolicyNetwork,
        value_network: AbstractValueNetwork,
        networks_are_recurrent: bool,
        horizon: int,
        clip_epsilon,
        num_epochs,
        mini_batch_size,
        entropy_coeff,
        gradient_max_norm,
        gamma,
        gae_lambda,
        policy_optimizer_args=None, 
        value_optimizer_args=None,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ):
    check_arguments(env=env, policy=policy, value_network=value_network)
    policy=policy.to(device)
    value_network=value_network.to(device)
    policy_optimizer, value_optimizer = build_optimizers(policy=policy, value_network=value_network, policy_optimizer_args=policy_optimizer_args, value_optimizer_args=value_optimizer_args)
    action_type = determine_action_type(env)
    do_wandb_stuff()
    obs, info = env.reset()
    trajectories = run_policy_in_env(policy=policy, env=env, start_obs=obs, horizon=horizon, network_input_creator=PPO_network_input_creator)
    obs, actions, rewards, next_obs, terminateds, truncateds, infos, old_log_probs, entropies = extract_and_make_tensor(trajectories, device)
    advantages, returns = compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, obs, next_obs, gamma=gamma, gae_lambda=gae_lambda, device=device)
    policy_optimizer, value_optimizer = build_optimizers(policy, value_network, policy_optimizer_args, value_optimizer_args)
    PPO_update_networks(policy, value_network, policy_optimizer, value_optimizer, num_epochs, obs, actions, old_log_probs, advantages, returns, networks_are_recurrent,
        action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm
        )
    
def PPO_network_input_creator(trajectories, obs):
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

def compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, obs, next_obs, gamma, gae_lambda, device):
    dones = terminateds | truncateds
    # 
    obs = torch.as_tensor(obs)
    if hasattr(value_network, "reset_hidden_state"):
        value_network.reset_hidden_state(batch_size=obs.shape[0], device=device)
    
    # needs grad
    values = value_network(obs)
    next_values = value_network(next_obs)

    advantages = torch.zeros_like(values, device=device)
    #gae = torch.zeros(rewards.shape[1:], device=device) if rewards.ndim > 1 else torch.tensor(0.0, device=device)
    gae = torch.zeros_like(values[0], device=device)
    # print(F"gae.shape: {gae.shape}")
    # print(F"values.shape: {values.shape}")
    # print(F"next_values.shape: {next_values.shape}")
    # print(F"rewards.shape: {rewards.shape}")
    # print(F"dones.shape: {dones.shape}")
    # print(F"advantages.shape (when they are only zero): {advantages.shape}")

    # Make sure rewards match values shape
    if (rewards.ndim==1):
        rewards = rewards.view(-1, 1)  # (T, 1)
    #dones = dones.view(-1, 1)      # (T, 1)
    #print(F"rewards.shape (after reshape): {rewards.shape}")

    for t in reversed(range(len(rewards))):
        mask = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_values[t] * mask - values[t]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t] = gae


    
    returns = advantages + values
    # print(F"advantages.shape : {advantages.shape}")
    # print(F"returns.shape: {returns.shape}")
    returns = returns.detach()
    advantages = advantages.detach()

    return advantages, returns

def PPO_update_networks(
        policy: AbstractPolicyNetwork, 
        value_network: AbstractValueNetwork, 
        policy_optimizer: torch.optim.Optimizer, 
        value_optimizer: torch.optim.Optimizer, 
        num_epochs, 
        obs, 
        actions, 
        old_log_probs, 
        advantages, 
        returns,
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
    
    if (networks_are_recurrent):
        if obs.ndim == 3:
            T, N, D = obs.shape
        elif obs.ndim == 2:
            N, D = obs.shape
            T = 1
        else:
            raise ValueError(F"obs.ndim = {obs.ndim} -> This is not implemented")
        num_samples = N
    else:
        if obs.ndim == 3:
            T, N, D = obs.shape #TODO: check if N and T should be switched
            obs = obs.reshape(T * N, D)
            if action_type == "discrete":
                actions = actions.reshape(T * N)
            elif action_type == "continuous":
                actions = actions.reshape(T * N, -1)
            else:
                raise ValueError(F"action_type not supported: {action_type}")
            old_log_probs = old_log_probs.reshape(T * N)
            advantages  = advantages.reshape(T * N)
            returns = returns.reshape(T * N)
            num_samples = T * N
        else:
            N, D = obs.shape
            num_samples = N
            T = 1
    #print(F"What PPO thinks:\n num_envs:{N}\n horizon: {T}\n obs_dim: {D}")
    for epoch in range(num_epochs):
        indices = torch.randperm(num_samples)
        for current_index in range(0, num_samples, mini_batch_size):
            idx = indices[current_index:current_index+mini_batch_size]
            obs_batch = obs[idx]
            actions_batch = actions[idx]
            old_log_probs_batch = old_log_probs[idx]
            returns_batch = returns[idx]
            # if (current_index == 0 and epoch == 0):
            #     print(F"returns has type: {type(returns)}")
            if (returns_batch.ndim == 1):
                # if (current_index == 0 and epoch == 0):
                #     print(F"returns batch had ndim 1, current shape: {returns_batch.shape}")
                returns_batch = returns_batch.unsqueeze(1)
            #     if (current_index == 0 and epoch == 0):
            #         print(F"after unsqueeze: {returns_batch.shape}")
            advantages_batch = advantages[idx]
            # if (current_index == 0 and epoch == 0):
            #     print(F"actions_batch.shape: {actions_batch.shape}")
        
                # Reset hidden states if recurrent
            if networks_are_recurrent:
                policy.reset_hidden_state(batch_size=obs_batch.shape[0], device=obs.device)
                value_network.reset_hidden_state(batch_size=obs_batch.shape[0], device=obs.device)
            # -- For the policy --
            # Note: Old entropies shouldnt be used because starting from the second iteration they are not accurate anymore
            new_log_probs_batch, new_entropies_batch = policy.get_log_probs_and_entropies(obs_batch, actions_batch)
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


    