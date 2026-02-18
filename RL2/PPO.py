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

def check_ppo_arguments(
        env: gym.Env,
        policy: BasePolicyNetwork,
        value_network: BaseValueNetwork
        ):
    assert isinstance(env, (gym.Env,  AsyncVectorEnv, SyncVectorEnv)), \
    f"Expected env to be gym.Env, SyncVectorEnv, or AsyncVectorEnv, but got {type(env).__name__}"
    assert isinstance(policy, BasePolicyNetwork), f"Expected policy to be AbstractPolicyNetwork, but got {type(policy).__name__}"
    assert isinstance(value_network, BaseValueNetwork), f"Expected value_network to be AbstractValueNetwork, but got {type(value_network).__name__}"
    action_number = determine_action_number(env)
    print(F"action_number is: {action_number}")
    action_dim_of_policy = policy.action_dimension
    print(F"action_dim of policy is: {action_dim_of_policy}")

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
        iterations,
        tbptt_chunk_size: int = 100,
        policy_optimizer_args=None, 
        value_optimizer_args=None,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_wandb : bool = False,
        ):
    
    check_ppo_arguments(env=env, policy=policy, value_network=value_network)
    policy=policy.to(device)
    value_network=value_network.to(device)
    policy_optimizer, value_optimizer = build_optimizers(policy=policy, value_network=value_network, policy_optimizer_args=policy_optimizer_args, value_optimizer_args=value_optimizer_args)
    action_type = determine_action_type(env)
    for iteration in range(iterations):
        obs, info = env.reset()
        print(f"\n=== Iteration {iteration + 1}/{iterations} ===")

        # Handle recurrent network hidden states
        if networks_are_recurrent:
            if isinstance(env.unwrapped, gym.vector.VectorEnv):
                batch_size = obs.shape[0]
            else:
                batch_size = 1
            policy.reset_hidden_state(batch_size=batch_size, device=device)

        trajectories, observation_metrics = run_policy_in_env(policy=policy, env=env, start_obs=obs, horizon=horizon, network_input_creator=network_input_creator)
        obs, actions, rewards, next_obs, terminateds, truncateds, infos, old_log_probs, network_inputs= extract_and_make_tensor(trajectories, device, action_type)

        with torch.no_grad():
            # Experiment with rewarding exploring states with higher mutual information
            mi_reshaped = torch.from_numpy(np.stack(trajectories["mutual_information"], axis=1))

            # Exp to ensure rewards are only positive, bounded by zero. No extra reward for exploring states with low MI
            # but higher reward bonus for exploring states with higher MI, so where model uncertainty is high
            #mi_bonus = (torch.exp(mi_reshaped) * 0.1).unsqueeze(-1) 
            #mi_bonus = mi_bonus.to(device)
        #
            #rewards = rewards + mi_bonus

            #print(f"Mean bonus for MI: {mi_bonus.mean()}")

        # In your training loop, right after extracting tensors
        #print(f"Policy std parameter: {policy.log_std.exp() if hasattr(policy, 'log_std') else 'N/A'}")
        advantages, returns = compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, gamma=gamma, gae_lambda=gae_lambda, network_inputs=network_inputs ,device=device)
        print(f"Advantages - min: {advantages.min():.2f}, max: {advantages.max():.2f}, mean: {advantages.mean():.2f}, std: {advantages.std():.2f}")
        print(f"Returns - min: {returns.min():.2f}, max: {returns.max():.2f}")

        # Match the exact shape from rollout - use the first network_input
        with torch.no_grad():
            # network_inputs has shape [N, T+1, obs_dim] after extract_and_make_tensor
            # Get the network input that was used for the first action
            if (networks_are_recurrent):
                policy.reset_hidden_state(batch_size=batch_size, device=device)
            first_network_input = network_inputs[:, 0, :]  # [N, obs_dim]
            if networks_are_recurrent:
                first_network_input = first_network_input.unsqueeze(1)
            first_actions = actions[:, 0].unsqueeze(1)  # [N, action_dim] or [N] for discrete
            
            test_log_prob, _ = policy.get_log_prob_and_entropy(first_network_input, first_actions)
            old_squeezed = old_log_probs[:, 0].squeeze(-1)  # Shape: [N]
            
            #print(f"Old log_probs (first timestep): {old_squeezed}")
            #print(f"Recomputed log_probs: {test_log_prob}")
            print(f"Difference: {(old_squeezed - test_log_prob).abs().mean():.6f}")
        training_metrics = PPO_update_networks(policy, value_network, policy_optimizer, value_optimizer, num_epochs, network_inputs, actions, old_log_probs, advantages, returns, networks_are_recurrent,
            action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm, tbptt_chunk_size=tbptt_chunk_size)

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
        network_input_creator,
        prev_network_input=None,
        tau_k=None,
        mi_history=None,
        device="cpu"):
    trajectories = {
            "obs": [],
            "reward": [],
            "action": [],
            "next_obs": [],
            "terminated": [],
            "truncated": [],
            "info": [],
            "log_prob": [],
            "network_inputs": [],
            "mutual_information": []
        }    
    is_vectorized = isinstance(env.unwrapped, gym.vector.VectorEnv) if hasattr(env, 'unwrapped') else False
    
    # --- Initialize dummy (all zero) previous rewards/actions/etc in case the network input creator needs it (as in RL2) ---
    #print(F"start_obs.shape: {start_obs.shape}")
    if is_vectorized:
        batch_size = start_obs.shape[0]
    else:
        batch_size = 1
    num_actions = determine_action_number(env)
    action_type = determine_action_type(env)
    if (prev_network_input is None):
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
        
        network_input = network_input_creator(start_obs, prev_actions, prev_rewards, prev_dones, action_type, num_actions, device=None)
        trajectories["network_inputs"].append(network_input)  # [N, D] or [N, T, D]
    else:
        network_input = prev_network_input
    #if network_input.ndim == 3 and network_input.shape[1] == 1:
    #    trajectories["network_inputs"].append(network_input[:, 0, :])  # [N, D]
    #else:
    
    
    # Initialise buffers for running rewards
    overall_rewards = []
    current_rewards = np.zeros(batch_size)

    # Track MI per episode
    episode_mi_sums = np.zeros(batch_size)
    episode_mi_counts = np.zeros(batch_size)
    completed_episode_mi_means = []
    
    # Initialize MI tracking (persist across episodes in same trial)
    if mi_history is None:
        mi_history = []
    if tau_k is None:
        tau_k = None  # Will be computed adaptively

    with torch.no_grad():
        obs = start_obs

        # Initialize for adaptive warmup approach
        WARMUP_STEPS = 50  # Number of steps before threshold stabilizes

        # Track exploration statistics
        explore_count = 0
        exploit_count = 0

        for time_step in range(horizon):

            # Save original hidden state before taking action to get proper uncertainty with MI
            policy_hidden_before_action = policy.get_hidden_state().clone()

            # Get mutual information measurement to log
            mi = policy.get_mutual_information(network_input, num_samples=10)

            # Convert MI to tensor consistently and send to device
            if isinstance(mi, torch.Tensor):
                mi_tensor = mi.to(device)
                mi_np = mi.cpu().numpy()
            else:
                mi_np = mi if isinstance(mi, np.ndarray) else np.array([mi])
                mi_tensor = torch.from_numpy(mi_np).to(device)

            # Handle single vs vectorized env
            if not is_vectorized:
                mi_np = np.array([mi_np]) if mi_np.ndim == 0 else mi_np
                if mi_tensor.ndim == 0:
                    mi_tensor = mi_tensor.unsqueeze(0)

            mi_history.append(mi_np)

            # Set hidden state to before doing MC Forward for actual action to be taken
            policy.set_hidden_state(policy_hidden_before_action)

            # === ADAPTIVE WARMUP THRESHOLD (across entire trial) ===
            total_steps = len(mi_history)  # Total steps across ALL episodes in this trial

            if total_steps < WARMUP_STEPS:
                tau_k = float(np.percentile(mi_np, 75))
                if total_steps == 1:
                    print(f"Trial warmup: tau_k will stabilize after {WARMUP_STEPS} total steps across all episodes")
            else:
                window_size = min(200, total_steps)
                all_mi = np.concatenate(mi_history[-window_size:])
                tau_k = float(np.percentile(all_mi, 75))

                if total_steps == WARMUP_STEPS:
                    print(f"Trial threshold stabilized at tau_k = {tau_k:.4f}")

            # Create exploration mask (boolean or float tensor) - on device
            explore_mask = (mi_tensor > tau_k).float().to(device)  # (N,) for vectorized, (1,) for single

            # Save original hidden state
            original_hidden = policy.get_hidden_state().clone()

            # === MIXED SAMPLING ===
            if explore_mask.sum() > 0:  # At least some envs should explore
                # Sample probabilistic actions for all
                actions_prob, log_probs = policy.sample_probabilistic_action(network_input)

                # Reset hidden state and get deterministic actions
                policy.set_hidden_state(original_hidden)
                actions_det = policy.get_deterministic_argmax_action(network_input)

                # Convert to tensors and send to device for mixing
                if isinstance(actions_prob, np.ndarray):
                    actions_prob = torch.from_numpy(actions_prob).to(device)
                elif isinstance(actions_prob, torch.Tensor):
                    actions_prob = actions_prob.to(device)

                if isinstance(actions_det, np.ndarray):
                    actions_det = torch.from_numpy(actions_det).to(device)
                elif isinstance(actions_det, torch.Tensor):
                    actions_det = actions_det.to(device)

                # Ensure explore_mask has correct shape for broadcasting
                if action_type == "continuous" and len(actions_prob.shape) != 1:
                    # actions shape: (N, action_dim)
                    explore_mask_expanded = explore_mask.unsqueeze(-1)  # (N, 1)
                else:
                    # actions shape: (N,) for discrete
                    explore_mask_expanded = explore_mask

                # Mix actions based on exploration mask (all on device)
                actions = actions_prob * explore_mask_expanded + \
                         actions_det * (1 - explore_mask_expanded)
                
                actions_for_log_prob = actions.clone()

                if len(actions_for_log_prob.shape) == 1:
                    actions_for_log_prob = actions_for_log_prob.unsqueeze(0)

                if len(actions_for_log_prob.shape) == 2:
                    actions_for_log_prob = actions_for_log_prob.unsqueeze(1)

                # For log_probs, recompute based on the actual mixed action
                policy.set_hidden_state(original_hidden)
                log_probs, _ = policy.get_log_prob_and_entropy(network_input.unsqueeze(1), actions_for_log_prob)

                # Convert log_probs to numpy for storage
                if isinstance(log_probs, torch.Tensor):
                    log_probs = log_probs.cpu().numpy()

                # Track exploration stats
                explore_count += int(explore_mask.sum().item())
                exploit_count += int((1 - explore_mask).sum().item())
            else:
                # All deterministic
                actions_det = policy.get_deterministic_argmax_action(network_input)

                # Send to device if needed
                if isinstance(actions_det, np.ndarray):
                    actions_det = torch.from_numpy(actions_det).to(device)
                elif isinstance(actions_det, torch.Tensor):
                    actions_det = actions_det.to(device)

                actions_for_log_prob = actions_det.clone()

                if len(actions_for_log_prob.shape) == 1:
                    actions_for_log_prob = actions_for_log_prob.unsqueeze(0)

                if len(actions_for_log_prob.shape) == 2:
                    actions_for_log_prob = actions_for_log_prob.unsqueeze(1)

                # Reset hidden state for log_prob computation
                policy.set_hidden_state(original_hidden)
                log_probs, _ = policy.get_log_prob_and_entropy(network_input.unsqueeze(1), actions_for_log_prob)

                # Convert to numpy
                if isinstance(log_probs, torch.Tensor):
                    log_probs = log_probs.cpu().numpy()

                actions = actions_det

                # Track stats
                exploit_count += batch_size

            # Ensure actions are in correct format for env.step (CPU numpy)
            if isinstance(actions, torch.Tensor):
                actions = actions.cpu().numpy()

            # Step environment
            next_obs, rewards, terminated, truncated, info = env.step(actions)

            # Construct network input for next iteration
            network_input = network_input_creator(next_obs, actions, rewards, 
                                                 terminated | truncated, action_type, 
                                                 num_actions, device=device)

            # Store trajectory information
            trajectories["obs"].append(obs)
            trajectories["action"].append(actions)
            trajectories["reward"].append(rewards)
            trajectories["next_obs"].append(next_obs)
            trajectories["terminated"].append(terminated)
            trajectories["truncated"].append(truncated)
            trajectories["info"].append(info)
            trajectories["log_prob"].append(log_probs)
            trajectories["mutual_information"].append(mi_np)

            trajectories["network_inputs"].append(network_input)

            # Track MI per episode
            episode_mi_sums += mi_np
            episode_mi_counts += 1

            # Track running rewards properly to handle early terminating environments
            current_rewards += rewards
            done_flags = terminated | truncated
            if is_vectorized:
                for e in range(batch_size):
                    if done_flags[e]:
                        overall_rewards.append(current_rewards[e])
                        current_rewards[e] = 0

                        # Track MI for completed episode
                        if episode_mi_counts[e] > 0:
                            episode_mean_mi = episode_mi_sums[e] / episode_mi_counts[e]
                            completed_episode_mi_means.append(episode_mean_mi)
                            episode_mi_sums[e] = 0
                            episode_mi_counts[e] = 0
            else:
                if done_flags:
                    overall_rewards.append(current_rewards[0])
                    current_rewards[0] = 0

                    if episode_mi_counts[0] > 0:
                        episode_mean_mi = episode_mi_sums[0] / episode_mi_counts[0]
                        completed_episode_mi_means.append(episode_mean_mi)
                        episode_mi_sums[0] = 0
                        episode_mi_counts[0] = 0

            # Check for pre horizon end
            if is_vectorized:
                if np.all(terminated) or np.all(truncated):
                    print(f"Premature termination at timestep {time_step}/{horizon}")
                    break
            else:
                if terminated or truncated:
                    print(f"Premature termination at timestep {time_step}/{horizon}")
                    break

            # for next time_step:
            obs = next_obs
            prev_actions = actions
            prev_rewards = rewards
            prev_dones = terminated | truncated


    # Calculate exploration statistics
    total_actions = explore_count + exploit_count
    exploration_ratio = explore_count / total_actions if total_actions > 0 else 0
    
    print(f"Exploration stats - Explore: {explore_count}, Exploit: {exploit_count}, Ratio: {exploration_ratio:.2%}")
    print(f"Final tau_k: {tau_k:.4f}")

    terminated_arr = np.stack(trajectories["terminated"])
    if terminated_arr.ndim == 3:
        terminated_arr = terminated_arr.squeeze(-1)

    num_terminated = terminated_arr.any(axis=0).sum()
    print(f"Trajectories that terminated naturally: {num_terminated}/{batch_size}")

    # --- Logging observation metrics using per-episode returns ---
    if len(overall_rewards) > 0:
        rewards_array = np.array(overall_rewards)
        mean_reward = rewards_array.mean()
        max_reward = rewards_array.max()
        min_reward = rewards_array.min()
        std_reward = rewards_array.std()
    else:
        mean_reward = max_reward = min_reward = std_reward = 0.0

    # MI metrics - just per-episode mean
    if len(completed_episode_mi_means) > 0:
        mean_mi_per_episode = np.mean(completed_episode_mi_means)
    else:
        # Fallback if no episodes completed
        mi_array = np.stack(trajectories["mutual_information"])
        mean_mi_per_episode = mi_array.mean()

    observation_metrics = {
        "Mean Rewards": mean_reward,
        "Max Rewards": max_reward,
        "Min Rewards": min_reward,
        "Std Rewards": std_reward,
        "Mean MI per Episode": mean_mi_per_episode,
    }

    return trajectories, observation_metrics, mi_history, tau_k



def compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, gamma, gae_lambda, network_inputs, device):
    N, T, _ = rewards.shape
    dones = terminateds | truncateds  # [N, T, 1]

    # Reset hidden state if value network is recurrent
    if hasattr(value_network, "reset_hidden_state"):
        value_network.reset_hidden_state(batch_size=N, device=device)

    with torch.no_grad():

        # Values from all T + 1 steps 
        all_values = value_network(network_inputs)

        if all_values.ndim == 1: #assumption: (T)
            all_values = all_values.unsqueeze(0)   # -> (1, T) 
        elif all_values.ndim == 3:# Assumption: (N, T, 1)
            all_values = all_values.squeeze(-1) # -> (N, T) -> Values are always scalar

        # Current values from T steps
        values = all_values[:, :T]

        # Next values from T timesteps
        next_values = all_values[:, 1:]

        # Mask next values with zeros in episodes that have ended before the end of the horizon
        next_values = next_values * (1.0 - terminateds.squeeze(-1).float())

    print(f"Values - min: {values.min():.2f}, max: {values.max():.2f}, mean: {values.mean():.2f}")
    print(f"Next values - min: {next_values.min():.2f}, max: {next_values.max():.2f}")
    print(f"Rewards - min: {rewards.min():.2f}, max: {rewards.max():.2f}, mean: {rewards.mean():.2f}")

    advantages = torch.zeros_like(values, device=device)
    gae = torch.zeros(N, device=device)   # scalar per environment
    rewards = rewards.squeeze(-1)        # [N, T] if it was [N, T, 1]
    dones = dones.squeeze(-1)            # [N, T] if it was [N, T, 1]
    terminateds = terminateds.squeeze(-1)

    for t in reversed(range(T)):
        mask = 1.0 - terminateds[:, t].float()    
        delta = rewards[:, t] + gamma * next_values[:, t] - values[:, t]  # [N]
        gae = delta + gamma * gae_lambda * mask * gae  # [N]
        advantages[:, t] = gae             # assign [N] to [N, T] column
    
    returns = advantages + values
    
    returns = returns.detach().unsqueeze(-1)
    advantages = advantages.detach().unsqueeze(-1)

    return advantages, returns

def PPO_update_networks(
        policy: BasePolicyNetwork, 
        value_network: BaseValueNetwork, 
        policy_optimizer: torch.optim.Optimizer, 
        value_optimizer: torch.optim.Optimizer, 
        num_epochs, 
        network_inputs, 
        actions, 
        old_log_probs, 
        advantages, 
        returns,
        networks_are_recurrent: bool,
        action_type: str,
        clip_epsilon: float,
        mini_batch_size: int,
        entropy_coeff: float,
        gradient_max_norm: float,
        tbptt_chunk_size: int = 100
        ):
    
    # Normalise globally
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8) 

    # Normalise per environment
    #advantages = (advantages - advantages.mean(dim=1, keepdim=True)) / (advantages.std(dim=1, unbiased=False, keepdim=True) + 1e-8) 
    
    value_loss_function = nn.MSELoss() 

    # Network inputs are T + 1 long to accomodate for next inputs and current inputs
    # Exclude the last input, as it is only necessary for gae
    print(F"network_inputs shape before dropping the last on T dimension: {network_inputs.shape}")
    network_inputs = network_inputs[:, :-1, :]
    print(F"network_inputs shape after dropping the last on T dimension: {network_inputs.shape}")

    ## Distinguish recurrent vs. Feedforward Networks for shape preprocessing
    N, T, D = network_inputs.shape
    if not networks_are_recurrent:
        network_inputs = network_inputs.reshape(N*T, D)
        if action_type == "continuous":
            actions = actions.reshape(N*T, actions.shape[-1])
        else:  # discrete
            actions = actions.reshape(N*T)
        old_log_probs = old_log_probs.reshape(N*T)
        advantages = advantages.reshape(N*T)  
        returns = returns.reshape(N*T)           
        num_samples = N*T
        total_timesteps = N*T
        tbptt_chunk_size = total_timesteps

    else:
        num_samples = N
        total_timesteps = T

    lambda_n = N * T
    p = policy.dropout_p
    length_scale = 10.0
    lambda_bayesian = (length_scale**2 * (1 - p)) / (2 * lambda_n)

    advantages = advantages.detach()
    old_log_probs = old_log_probs.detach()


    policy_ratios = []
    entropy_losses = []
    policy_losses = []
    value_losses = []
    kl_divs = []

    for epoch in range(num_epochs):
        # Everything is shape (N * T, D) for FF -> batching random steps together
        # For RNNs, shape is maintained as (N, T, D) -> complete trajectories are batched together, but the timesteps and their sequence are not touched
        # Means: FF -> (N * T, D) -> batch any random step from any env | RNNs -> (N, T, D) -> batch along N: if 100 envs and batch size is 10, we take (10, T, D) and process them,
        # leaving the temporal structure untouched
        indices = torch.randperm(num_samples)

        for current_index in range(0, num_samples, mini_batch_size):
            #if networks_are_recurrent and current_index == 0 and epoch == 0:
            #    h_norm = policy.hidden_state.norm().item()
            #    print(f"Policy hidden state norm: {h_norm:.4f}")
            envs_batch_idx = indices[current_index:min(current_index + mini_batch_size, num_samples)]

            net_inputs_batch = network_inputs[envs_batch_idx]
            actions_batch = actions[envs_batch_idx]
            old_log_probs_batch = old_log_probs[envs_batch_idx]
            returns_batch = returns[envs_batch_idx]
            advantages_batch = advantages[envs_batch_idx]

            if (old_log_probs_batch.ndim == 3):
                old_log_probs_batch = old_log_probs_batch.squeeze(-1)
            if (advantages_batch.ndim == 3):
                advantages_batch = advantages_batch.squeeze(-1)
            
            if networks_are_recurrent:
                batch_size = len(envs_batch_idx)
                policy.reset_hidden_state(batch_size=batch_size, device=network_inputs.device)
                value_network.reset_hidden_state(batch_size=batch_size, device=network_inputs.device)

            # Loop for truncated backpropagation through time
            # If recurrent, total timesteps is T and chunk size is used
            # If not recurrent, original batches are used, and
            # only one loop happens as the tbptt chunk size is equal to the entire
            # batch size N*T, equalling normal FF training

            for t_start in range(0, total_timesteps, tbptt_chunk_size):
                t_end = min(t_start + tbptt_chunk_size, total_timesteps)

                # Recurrent: Correct indexing to retrieve time chunks
                if networks_are_recurrent:
                    net_inputs_chunk = net_inputs_batch[:, t_start:t_end, :]
                    actions_chunk = actions_batch[:, t_start:t_end, :]
                    old_log_probs_chunk = old_log_probs_batch[:, t_start:t_end]
                    returns_chunk = returns_batch[:, t_start:t_end, :]
                    advantages_chunk = advantages_batch[:, t_start:t_end]

                    # Detach hidden states to truncate gradients
                    policy.detach_hidden_state()
                    value_network.detach_hidden_state()
                
                # Non-recurrent: one pass in the loop, where the entire batch is the time chunk (normal baclpropagation)
                else: 
                    net_inputs_chunk = net_inputs_batch
                    actions_chunk = actions_batch
                    old_log_probs_chunk = old_log_probs_batch
                    returns_chunk = returns_batch
                    advantages_chunk = advantages_batch

                # -- For the policy --

                net_inputs_shape = net_inputs_chunk.shape
                actions_shape = actions_chunk.shape
                #print(F"actions shape = {actions_shape}")
                #print(F"net_inputs_shape = {net_inputs_shape}")

                # Last dimension is always different, we only want to check that all dims before the last one are the same
                for shape_idx in range(actions.ndim - 1):
                    assert net_inputs_shape[shape_idx] == actions_shape[shape_idx], f"Dimension size mismatch in dimension {shape_idx}: net_inputs {net_inputs_shape[shape_idx]}, actions {actions_shape[shape_idx]}"

                new_log_probs_chunk, entropies_chunk = policy.get_log_prob_and_entropy(net_inputs_chunk, actions_chunk)
                # print(F"new_log_probs_batch: {new_log_probs_batch.shape}")
                # print(F"old_log_probs_batch: {old_log_probs_batch.shape}")
                assert new_log_probs_chunk.shape == old_log_probs_chunk.shape, f"Shape mismatch: new_logs {new_log_probs_chunk.shape}, old_logs {old_log_probs_chunk.shape}"
                # -> The following must not be the case for discrete actions space, actions will be (N,T) there and not (N,T,_)
                #assert net_inputs_batch.ndim == actions_batch.ndim, f"Dimensions mismatch: net inputs batch {net_inputs_batch.ndim} actions batch {actions_batch.ndim}"

                ratios = torch.exp(new_log_probs_chunk - old_log_probs_chunk)
                unclippeds = ratios * advantages_chunk
                clippeds = torch.clamp(ratios, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_chunk
                pure_objectives = torch.min(unclippeds, clippeds)

                # entropy loss term for exploration
                entropy_loss = entropies_chunk.mean()

                # getting L2 regularisation
                l2_reg = policy.get_l2_regularization() * lambda_bayesian

                # compute loss ('-' because we maximize)
                policy_loss = -pure_objectives.mean() - (entropy_coeff * entropy_loss) + l2_reg
                policy_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=gradient_max_norm)
                policy_optimizer.step()

                # -- For the value_network --
                value_preds = value_network(net_inputs_chunk)
                if value_preds.shape[0] == 1: # (1,T,?) -> (T,?) (happens for single env)
                    value_preds = value_preds.squeeze(0)
                if value_preds.shape[-1] == 1: # 
                    value_preds = value_preds.squeeze(-1)
                if returns_chunk.ndim == 3 and returns_chunk.shape[-1] == 1:
                    returns_chunk = returns_chunk.squeeze(-1)  # shape -> (N, T)
                if returns_chunk.ndim == 2 and returns_chunk.shape[0] == 1:
                   returns_chunk = returns_chunk.squeeze(0)  # shape -> (T)

                assert value_preds.shape == returns_chunk.shape, f"Shape mismatch: value_preds {value_preds.shape}, returns_chunk {returns_chunk.shape}"

                value_loss = value_loss_function(value_preds, returns_chunk)
                value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    value_network.parameters(),
                    max_norm=gradient_max_norm
                )
                value_optimizer.step()

                # Storing values for logging
                kl_div = (old_log_probs_chunk - new_log_probs_chunk).mean().item()
                kl_divs.append(kl_div)
                # EARLY STOPPING
                #if len(kl_divs) > 0 and np.mean(kl_divs) > 0.015:  # target_kl threshold
                #    print(f"Early stop at epoch {epoch} due to KL={np.mean(kl_divs):.4f}")
                #    return {
                #        "Policy Loss": np.mean(policy_losses) if policy_losses else 0,
                #        "Value Loss": np.mean(value_losses) if value_losses else 0,
                #        "Entropy": np.mean(entropy_losses) if entropy_losses else 0,
                #        "Approx KL Divergence": np.mean(kl_divs)
                #    }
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




    