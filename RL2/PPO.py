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

from .utils import build_optimizers
from .utils import determine_action_type
from  .utils import extract_and_make_tensor
from .utils import determine_action_number

def check_ppo_arguments(
        env: gym.Env,
        policy: BasePolicyNetwork,
        value_network: BaseValueNetwork
        ):
    
    '''
    Validates that the arguments passed to the PPO training loop are of the correct types.
    Prints the action number of the environment and the action dimension of the policy for
    manual verification.

    Args:
        env (gym.Env): The environment to validate. Must be a gym.Env, SyncVectorEnv, or AsyncVectorEnv.
        policy (BasePolicyNetwork): The policy network to validate. Must be a BasePolicyNetwork instance.
        value_network (BaseValueNetwork): The value network to validate. Must be a BaseValueNetwork instance.
    '''
    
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
    
    '''
    Standard PPO training loop for single-task reinforcement learning. Collects a trajectory
    by running the policy in the environment for one episode per iteration, computes GAE
    advantages and returns, and then updates the policy and value networks using the PPO
    clipped objective.

    Args:
        env (gym.Env): The environment to train in. Supports single and vectorised environments.
        policy (BasePolicyNetwork): The policy network to be trained.
        value_network (BaseValueNetwork): The value network used for advantage estimation.
        networks_are_recurrent (bool): Whether the policy and value networks are recurrent (GRU-based).
            If True, hidden states are reset at the start of each episode and TBPTT is used during updates.
        horizon (int): Maximum number of timesteps to run per episode.
        clip_epsilon (float): PPO clipping parameter for the policy ratio.
        num_epochs (int): Number of PPO update epochs per iteration.
        mini_batch_size (int): Mini-batch size for PPO updates.
        entropy_coeff (float): Coefficient for the entropy bonus in the PPO loss.
        gradient_max_norm (float): Maximum norm for gradient clipping.
        gamma (float): Discount factor for reward computation.
        gae_lambda (float): Lambda parameter for Generalised Advantage Estimation (GAE).
        network_input_creator (callable): Function that constructs the network input from observations
            and auxiliary information (previous action, reward, done). For vanilla PPO this should
            simply return the observation.
        iterations (int): Total number of training iterations to run.
        tbptt_chunk_size (int): Chunk size for Truncated Backpropagation Through Time (TBPTT).
            Only used when networks_are_recurrent is True. Defaults to 100.
        policy_optimizer_args (dict): Keyword arguments passed to the policy optimizer (e.g. lr). Defaults to None.
        value_optimizer_args (dict): Keyword arguments passed to the value network optimizer (e.g. lr). Defaults to None.
        device (torch.device): Device to run training on. Defaults to CUDA if available, else CPU.
        use_wandb (bool): Whether to log metrics to Weights & Biases. Defaults to False.
    '''
    
    # Check for proper input arguments before proceeding
    check_ppo_arguments(env=env, policy=policy, value_network=value_network)

    # Instantiating optimisers, sending networks to device
    policy=policy.to(device)
    value_network=value_network.to(device)
    policy_optimizer, value_optimizer = build_optimizers(policy=policy, value_network=value_network, policy_optimizer_args=policy_optimizer_args, value_optimizer_args=value_optimizer_args)
    action_type = determine_action_type(env)

    # Training Loop start
    for iteration in range(iterations):

        obs, info = env.reset()
        print(f"\n=== Iteration {iteration + 1}/{iterations} ===")

        # Handle recurrent network hidden states - reset at the start of each episode
        if networks_are_recurrent:
            if isinstance(env.unwrapped, gym.vector.VectorEnv):
                batch_size = obs.shape[0]
            else:
                batch_size = 1
            policy.reset_hidden_state(batch_size=batch_size, device=device)

        # Run an episode for all of the batched environments or a single env as well
        trajectories, observation_metrics = run_policy_in_env(
            policy=policy, 
            env=env, 
            start_obs=obs, 
            horizon=horizon, 
            network_input_creator=network_input_creator, 
            device=device)
        
        # Extract episode metrics into tensors for network updates
        obs, actions, rewards, next_obs, terminateds, truncateds, infos, old_log_probs, network_inputs= extract_and_make_tensor(trajectories, device, action_type)

        # Compute advantages and returns according to the PPO Actor-Critic Algorithm
        advantages, returns = compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, gamma=gamma, gae_lambda=gae_lambda, network_inputs=network_inputs ,device=device)

        # Update networks using returns for value network and advantages, as well as log probabilities, for policy network, as in actor-critic algorithms
        # Collect training metrics for logging
        training_metrics = PPO_update_networks(policy, value_network, policy_optimizer, value_optimizer, num_epochs, network_inputs, actions, old_log_probs, advantages, returns, networks_are_recurrent,
            action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm, tbptt_chunk_size=tbptt_chunk_size)

        overall_metrics = observation_metrics | training_metrics

        # Print and log all metrics per episode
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
        device="cpu"):
    
    '''
    Runs the policy in the environment for up to horizon timesteps, collecting a full trajectory.
    Handles both single and vectorised environments. Tracks per-episode returns, correctly
    resetting running reward accumulators when environments terminate early.

    Args:
        policy (BasePolicyNetwork): The policy network used to sample actions.
        env (gym.Env): The environment to run the policy in. Supports single and vectorised environments.
        horizon (int): Maximum number of timesteps to run per episode.
        start_obs: Initial observation returned by env.reset(), of shape [obs_dim] or [N, obs_dim].
        network_input_creator (callable): Function that constructs the network input from the current
            observation and auxiliary information (previous action, reward, done).
        prev_network_input (torch.Tensor or None): Optional previous network input for continuing
            a trajectory across episodes (used in RL²). If None, inputs are initialised from zeros.
            Defaults to None.
        device (str or torch.device): Device to run computations on. Defaults to "cpu".

    Returns:
        trajectories (dict): Dictionary containing lists of per-timestep trajectory data with keys:
            "obs", "reward", "action", "next_obs", "terminated", "truncated", "info", "log_prob",
            and "network_inputs" (length T+1 to accommodate current and next inputs for GAE).
        observation_metrics (dict): Dictionary of episode-level reward statistics with keys:
            "Mean Rewards", "Max Rewards", "Min Rewards", "Std Rewards".
    '''
    
    # Initialise episode trajectories buffer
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
        
        }    
    
    # Recognise vectorised environments for proper forward pass handling later on
    is_vectorized = isinstance(env.unwrapped, gym.vector.VectorEnv) if hasattr(env, 'unwrapped') else False
    
    if is_vectorized:
        batch_size = start_obs.shape[0]
    else:
        batch_size = 1

    num_actions = determine_action_number(env)
    action_type = determine_action_type(env)

    # Handle network inputs in case augmented inputs are being used. Individually designed network input creator handles the creation of the
    # new input. Network input creator has to be programmed by one depending what is needed for the given algorithm.
    # For normal ppo: network input creator should simply return obs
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
        network_input = network_input_creator(start_obs, prev_actions, prev_rewards, prev_dones, action_type, num_actions, device=device)
        trajectories["network_inputs"].append(network_input)  # [N, D] or [N, T, D]
    else:
        network_input = prev_network_input  
    
    # Initialise buffers for running rewards
    overall_rewards = []
    current_rewards = np.zeros(batch_size)
    
    # Start episode
    with torch.no_grad():

        obs = start_obs
        for time_step in range(horizon):

            actions, log_probs = policy.sample_probabilistic_action(network_input)
            next_obs, rewards, terminated, truncated, info = env.step(actions)

            # Construct network input for next iteration
            network_input = network_input_creator(next_obs, actions, rewards, terminated | truncated, action_type, num_actions, device=device)

            # Store trajectory information
            trajectories["obs"].append(obs)
            trajectories["action"].append(actions)
            trajectories["reward"].append(rewards)
            trajectories["next_obs"].append(next_obs)
            trajectories["terminated"].append(terminated)
            trajectories["truncated"].append(truncated)
            trajectories["info"].append(info)
            trajectories["log_prob"].append(log_probs)

            # Network inputs is 1 element longer than the horizon to accomodate current and next inputs
            trajectories["network_inputs"].append(network_input)  # [N, D] or [N, T, D]

            # Track running rewards properly to handle early terminating environments
            current_rewards += rewards  # shape: [batch_size]
            done_flags = terminated | truncated

            if is_vectorized:
                for e in range(batch_size):
                    if done_flags[e]:
                        overall_rewards.append(current_rewards[e])
                        current_rewards[e] = 0  # reset for next episode
            else:
                if done_flags:
                    overall_rewards.append(current_rewards[0])
                    current_rewards[0] = 0

            # Check for pre horizon end
            #if is_vectorized:
            #    if np.all(terminated) or np.all(truncated):
            #        print(f"premature termination in time step {time_step} of {horizon}")
            #        break
            #else:
            #    if terminated or truncated:
            #        print(f"premature termination in time step {time_step} of {horizon}")
            #        break

            # for next time_step:
            obs = next_obs
            prev_actions = actions
            prev_rewards = rewards
            prev_dones = terminated | truncated

    for e in range(batch_size):
        if current_rewards[e] > 0:  # Episode was still running
            overall_rewards.append(current_rewards[e])

    terminated_arr = np.stack(trajectories["terminated"])  # [T, N] or [T, N, 1]
    if terminated_arr.ndim == 3:
        terminated_arr = terminated_arr.squeeze(-1)  # [T, N, 1] -> [T, N]

    num_terminated = terminated_arr.any(axis=0).sum()  # Any along time, sum across envs

    # Logging observation metrics using per-episode returns
    if len(overall_rewards) > 0:
        rewards_array = np.array(overall_rewards)
        mean_reward = rewards_array.mean()
        max_reward = rewards_array.max()
        min_reward = rewards_array.min()
        std_reward = rewards_array.std()

    else:
        # If no episode ended during this rollout
        mean_reward = max_reward = min_reward = std_reward = 0.0

    # Assemble and return observation metrics
    observation_metrics = {
        "Mean Rewards": mean_reward,
        "Max Rewards": max_reward,
        "Min Rewards": min_reward,
        "Std Rewards": std_reward
    }
    
    return trajectories, observation_metrics


def compute_advantages_and_returns(
        value_network, 
        rewards, 
        terminateds, 
        truncateds, 
        gamma, 
        gae_lambda, 
        network_inputs, # Should be simple obs for vanilla PPO, comes from network input creator 
        device
    ):

    '''
    Computes GAE advantages and returns for standard PPO. Unlike the RL² variant, episode
    terminations and truncations are used to mask the GAE computation between episodes,
    ensuring that value bootstrapping does not bleed across episode boundaries within a rollout.

    Args:
        value_network (BaseValueNetwork): The value network used to estimate state values.
        rewards (torch.Tensor): Reward tensor of shape (N, T, 1), where N is the number of
            environments and T is the number of timesteps.
        terminateds (torch.Tensor): Boolean tensor of shape (N, T, 1) indicating terminal transitions.
        truncateds (torch.Tensor): Boolean tensor of shape (N, T, 1) indicating truncated transitions.
        gamma (float): Discount factor for future rewards.
        gae_lambda (float): Lambda parameter for Generalised Advantage Estimation (GAE).
        network_inputs (torch.Tensor): Full sequence of network inputs of shape (N, T+1, input_dim),
            including the next-step input at the final position for bootstrapping.
        device (torch.device): Device on which computations are performed.

    Returns:
        advantages (torch.Tensor): Computed GAE advantages of shape (N, T, 1), detached from the computation graph.
        returns (torch.Tensor): Computed returns (advantages + values) of shape (N, T, 1), detached from the computation graph.
    '''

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

    advantages = torch.zeros_like(values, device=device)
    gae = torch.zeros(N, device=device)   # scalar per environment
    rewards = rewards.squeeze(-1)        # [N, T] if it was [N, T, 1]
    dones = dones.squeeze(-1)            # [N, T] if it was [N, T, 1]
    terminateds = terminateds.squeeze(-1)

    for t in reversed(range(T)):
        mask = 1.0 - dones[:, t].float()    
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
        tbptt_chunk_size: int = 100,
        ):
    
    '''
    Performs PPO network updates for both the policy and value networks over multiple epochs.
    Supports both feedforward and recurrent networks. For feedforward networks, all timesteps
    are flattened and batched randomly. For recurrent networks, full trajectories are batched
    along the environment dimension and Truncated Backpropagation Through Time (TBPTT) is used
    to process sequences in chunks.

    Args:
        policy (BasePolicyNetwork): The policy network to be updated.
        value_network (BaseValueNetwork): The value network to be updated.
        policy_optimizer (torch.optim.Optimizer): Optimizer for the policy network.
        value_optimizer (torch.optim.Optimizer): Optimizer for the value network.
        num_epochs (int): Number of PPO update epochs to perform over the collected data.
        network_inputs (torch.Tensor): Network input tensor of shape (N, T+1, input_dim). The last
            timestep is excluded before updates as it is only used for GAE bootstrapping.
        actions (torch.Tensor): Collected actions of shape (N, T) for discrete or (N, T, act_dim)
            for continuous action spaces.
        old_log_probs (torch.Tensor): Log probabilities of actions under the behaviour policy,
            of shape (N, T) or (N, T, 1).
        advantages (torch.Tensor): GAE advantages of shape (N, T, 1).
        returns (torch.Tensor): Target returns for the value network of shape (N, T, 1).
        networks_are_recurrent (bool): Whether the networks are recurrent. Determines batching
            strategy and whether TBPTT is applied.
        action_type (str): Either "discrete" or "continuous".
        clip_epsilon (float): PPO clipping parameter for the policy ratio.
        mini_batch_size (int): Number of samples (environments for recurrent, timesteps for
            feedforward) per mini-batch.
        entropy_coeff (float): Coefficient for the entropy bonus in the policy loss.
        gradient_max_norm (float): Maximum norm for gradient clipping applied to both networks.
        tbptt_chunk_size (int): Number of timesteps per TBPTT chunk. Only used when
            networks_are_recurrent is True. Defaults to 100.

    Returns:
        training_metrics (dict): Dictionary of mean training statistics over all epochs and
            mini-batches with keys: "Policy Loss", "Value Loss", "Entropy", "Approx KL Divergence".
    '''
    
    # Normalise advantages globally
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8) 
    
    value_loss_function = nn.MSELoss() 

    # Network inputs are T + 1 long to accomodate for next inputs and current inputs
    # Exclude the last input, as it is only necessary for gae
    network_inputs = network_inputs[:, :-1, :]

    ## Distinguish Recurrent vs. Feedforward Networks for shape preprocessing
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

    advantages = advantages.detach()
    old_log_probs = old_log_probs.detach()

    # Initialise training metric buffers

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

            # Take batches according to random indices
            envs_batch_idx = indices[current_index:min(current_index + mini_batch_size, num_samples)]

            net_inputs_batch = network_inputs[envs_batch_idx]
            actions_batch = actions[envs_batch_idx]
            old_log_probs_batch = old_log_probs[envs_batch_idx]
            returns_batch = returns[envs_batch_idx]
            advantages_batch = advantages[envs_batch_idx]

            # Reshape for compatibility if needed, last dimension for log probabilites and advantages is always 1, entries are scalars
            if (old_log_probs_batch.ndim == 3):
                old_log_probs_batch = old_log_probs_batch.squeeze(-1)
            if (advantages_batch.ndim == 3):
                advantages_batch = advantages_batch.squeeze(-1)
            
            # Reset hidden state per update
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

                    # Handle continuous vs discrete actions
                    if actions_batch.ndim == 2:
                        actions_chunk = actions_batch[:, t_start:t_end]
                    else:
                        actions_chunk = actions_batch[:, t_start:t_end, :]

                    old_log_probs_chunk = old_log_probs_batch[:, t_start:t_end]
                    returns_chunk = returns_batch[:, t_start:t_end, :]
                    advantages_chunk = advantages_batch[:, t_start:t_end]

                    # Detach hidden states to truncate gradients
                    policy.detach_hidden_state()
                    value_network.detach_hidden_state()
                
                # Non-recurrent: one pass in the loop, where the entire batch is the time chunk (normal backpropagation)
                else: 
                    net_inputs_chunk = net_inputs_batch
                    actions_chunk = actions_batch
                    old_log_probs_chunk = old_log_probs_batch
                    returns_chunk = returns_batch
                    advantages_chunk = advantages_batch

                # -- For the policy --
                net_inputs_shape = net_inputs_chunk.shape
                actions_shape = actions_chunk.shape

                # Last dimension is always different, we only want to check that all dims before the last one are the same
                for shape_idx in range(actions.ndim - 1):
                    assert net_inputs_shape[shape_idx] == actions_shape[shape_idx], f"Dimension size mismatch in dimension {shape_idx}: net_inputs {net_inputs_shape[shape_idx]}, actions {actions_shape[shape_idx]}"

                # Calculate new log probabilites to get gradient against old log probabilities, as well as newest entropies for policy objective function
                new_log_probs_chunk, entropies_chunk = policy.get_log_prob_and_entropy(net_inputs_chunk, actions_chunk)

                assert new_log_probs_chunk.shape == old_log_probs_chunk.shape, f"Shape mismatch: new_logs {new_log_probs_chunk.shape}, old_logs {old_log_probs_chunk.shape}"
                # -> The following must not be the case for discrete actions space, actions will be (N,T) there and not (N,T,_)
                #assert net_inputs_batch.ndim == actions_batch.ndim, f"Dimensions mismatch: net inputs batch {net_inputs_batch.ndim} actions batch {actions_batch.ndim}"

                # Calculate log prob gradient of policy and multiply with advantages (objective function of policy) - clip as in PPO paper
                ratios = torch.exp(new_log_probs_chunk - old_log_probs_chunk)
                unclippeds = ratios * advantages_chunk
                clippeds = torch.clamp(ratios, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_chunk
                pure_objectives = torch.min(unclippeds, clippeds)

                # Entropy loss term for exploration
                entropy_loss = entropies_chunk.mean()

                # Compute loss ('-' because we maximize)
                policy_loss = -pure_objectives.mean() - (entropy_coeff * entropy_loss)
                policy_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=gradient_max_norm)
                policy_optimizer.step()

                # -- For the value_network --
                value_preds = value_network(net_inputs_chunk)

                # Reshape prediction shapes for compatibility
                if value_preds.shape[0] == 1: # (1,T,?) -> (T,?) (happens for single env)
                    value_preds = value_preds.squeeze(0)
                if value_preds.shape[-1] == 1: # 
                    value_preds = value_preds.squeeze(-1)
                if returns_chunk.ndim == 3 and returns_chunk.shape[-1] == 1:
                    returns_chunk = returns_chunk.squeeze(-1)  # shape -> (N, T)
                if returns_chunk.ndim == 2 and returns_chunk.shape[0] == 1:
                   returns_chunk = returns_chunk.squeeze(0)  # shape -> (T)

                assert value_preds.shape == returns_chunk.shape, f"Shape mismatch: value_preds {value_preds.shape}, returns_chunk {returns_chunk.shape}"

                # Adding value function coefficient according to online implementations (Octavio Pappalardo, Lucas Lingle)
                # Calculate MSE Loss between target and online value networks (Value Network Objective Function)
                value_loss = 0.5 * value_loss_function(value_preds, returns_chunk)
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

                # Add training metrics to buffers
                policy_ratios.append(ratios.mean().item())
                entropy_losses.append(entropy_loss.item())
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())

    # Assemble and return training metrics
    training_metrics = {
        "Policy Loss": np.mean(policy_losses),
        "Value Loss": np.mean(value_losses),
        "Entropy": np.mean(entropy_losses),
        "Approx KL Divergence": np.mean(kl_divs)
    }

    return training_metrics