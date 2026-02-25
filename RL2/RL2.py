import numpy as np
import torch
from RL2.TaskFactory import TaskFactory
from RL2.PolicyNetwork import GRUPolicyNetwork
from RL2.ValueNetwork import GRUValueNetwork
from gymnasium.vector import VectorEnv
import wandb
from RL2.PPO import run_policy_in_env, PPO_update_networks
from RL2.utils import determine_action_type, build_optimizers, extract_and_make_tensor

import torch.nn.functional as F

def RL2_training_loop(
        policy: GRUPolicyNetwork, 
        value_network: GRUValueNetwork,
        MDP_sampler: TaskFactory,
        trials: int,
        episodes_per_trial: int,
        horizon: int,
        gamma,
        gae_lambda,
        num_epochs,
        clip_epsilon,
        mini_batch_size, entropy_coeff, gradient_max_norm,
        policy_optimizer_args={},
        value_optimizer_args={},
        device =torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        use_wandb: bool = False,
        tbptt_chunk_size: int = 100,
        track_successes: bool = False
        
        # From the paper:
        # "inner Policy is optimized by standard off the shelf algo" (i.e. PPO)
        # "variance reduction of policy gradient with: baseline (RNN with GRU building blocks) and GAE (lambda-averaged-bellman operator)"
):
    '''
    Main RL² (RL-squared) training loop. Implements meta-reinforcement learning where a recurrent policy
    (GRU-based) learns to adapt to new tasks within a trial by retaining hidden state across episodes.
    The policy is optimized using PPO over entire trials rather than individual episodes, allowing it to
    learn exploration/exploitation strategies across episode boundaries.

    At each trial, a new MDP is sampled from the task distribution. The policy and value network hidden
    states are reset only at trial boundaries (not between episodes), enabling the recurrent network to
    accumulate context across episodes. After all episodes in a trial are collected, PPO updates are
    performed treating the full trial trajectory as a single sequence.

    Args:
        policy (GRUPolicyNetwork): The recurrent policy network to be trained.
        value_network (GRUValueNetwork): The recurrent value/baseline network for GAE computation.
        MDP_sampler (TaskFactory): Task factory that samples a new MDP/environment per trial.
        trials (int): Total number of trials (meta-episodes) to train for.
        episodes_per_trial (int): Number of episodes to run per trial before performing a PPO update.
        horizon (int): Maximum number of timesteps per episode.
        gamma (float): Discount factor for reward computation.
        gae_lambda (float): Lambda parameter for Generalised Advantage Estimation (GAE).
        num_epochs (int): Number of PPO update epochs per trial.
        clip_epsilon (float): PPO clipping parameter for the policy ratio.
        mini_batch_size (int): Mini-batch size for PPO updates.
        entropy_coeff (float): Coefficient for the entropy bonus in the PPO loss.
        gradient_max_norm (float): Maximum norm for gradient clipping.
        policy_optimizer_args (dict): Keyword arguments passed to the policy optimizer (e.g. lr). Defaults to {}.
        value_optimizer_args (dict): Keyword arguments passed to the value network optimizer (e.g. lr). Defaults to {}.
        device (torch.device): Device to run training on. Defaults to CUDA if available, else CPU.
        use_wandb (bool): Whether to log metrics to Weights & Biases. Defaults to False.
        tbptt_chunk_size (int): Chunk size for Truncated Backpropagation Through Time (TBPTT) during PPO updates. Defaults to 100.
        track_successes (bool): Whether to track and log per-episode success rates (requires 'success' key in env info). Defaults to False.
    '''
    
    policy=policy.to(device)
    value_network=value_network.to(device)

    policy_optimizer, value_optimizer = build_optimizers(
        policy=policy,
        value_network=value_network,
        policy_optimizer_args=policy_optimizer_args,
        value_optimizer_args=value_optimizer_args
    )
    
    # Global step counter for continuous episode tracking
    global_episode = 0
    
    # Configure WandB to use separate step counters for different metric types
    if use_wandb:
        wandb.define_metric("episode/global_episode")
        wandb.define_metric("episode/*", step_metric="episode/global_episode")
        wandb.define_metric("trial/trial_number")
        wandb.define_metric("trial/*", step_metric="trial/trial_number")
        wandb.define_metric("training/*", step_metric="trial/trial_number")
    
    print(F"total_trials: {trials}")
    print(F"episodes per trial: {episodes_per_trial}")

    for trial in range(trials):

        # Sample tasks from Task Factory per trial and initialise buffers
        current_env = MDP_sampler.sample()
        action_type = determine_action_type(current_env)

        if isinstance(current_env, VectorEnv):
            batch_size = current_env.num_envs
        else:
            batch_size = 1

        # Hidden state is only reset at the start of a trial and not between episodes
        policy.reset_hidden_state(batch_size=batch_size)
        value_network.reset_hidden_state(batch_size=batch_size)

        tr_obs = []
        tr_actions = []
        tr_rewards = []
        tr_next_obs = []
        tr_terminateds = []
        tr_truncateds = []
        tr_infos = []
        tr_old_log_probs = []
        tr_network_inputs = []
        tr_episode_metrics = []
        prev_network_input = None

        for episode in range(episodes_per_trial):
                
                obs, info = current_env.reset()

                # Run a full episode for all environments in a trial
                episode_trajectory, ep_obs_metrics = run_policy_in_env(
                    policy, 
                    current_env, 
                    horizon, 
                    obs, 
                    RL2_policy_input_creator, 
                    prev_network_input=prev_network_input)
                
                # Extract specific metrics per episode
                ep_obs, ep_actions, ep_rewards, ep_next_obs, ep_terminateds, ep_truncateds, ep_infos, ep_old_log_probs, ep_network_inputs = extract_and_make_tensor(episode_trajectory,device, action_type)

                # Track successes
                if track_successes:

                    envs_ever_succeeded = np.zeros(batch_size, dtype=bool) #Initialize to 'no env ever succeeded'
                    first_success_timestep = np.full(batch_size, -1, dtype=int) # -1 means "never"

                    for t, info_step in enumerate(ep_infos):
                        if 'success' in info_step:
                            success_mask = np.array(info_step['success']).astype(bool)
                            newly_successful = success_mask & ~envs_ever_succeeded
                            first_success_timestep[newly_successful] = t
                            envs_ever_succeeded |= success_mask
                    ep_success_percentage = envs_ever_succeeded.mean() * 100

                # Add episode metrics to buffers for trial
                tr_obs.append(ep_obs)
                tr_actions.append(ep_actions)
                tr_rewards.append(ep_rewards)
                tr_next_obs.append(ep_next_obs)
                tr_terminateds.append(ep_terminateds)
                tr_truncateds.append(ep_truncateds)
                tr_infos.append(ep_infos)
                tr_old_log_probs.append(ep_old_log_probs)
                tr_network_inputs.append(ep_network_inputs)
                tr_episode_metrics.append(ep_obs_metrics)
                prev_network_input = ep_network_inputs[:, -1, :]

                print(f"\nTrial {trial + 1}/{trials}, Episode {episode + 1}/{episodes_per_trial}")
                for key, value in ep_obs_metrics.items():
                    print(f"{key}: {value}")
                print("\n")

                if use_wandb:
                    # Log per-episode metrics with "episode/" prefix for continuous tracking
                    episode_log = {
                        "episode/global_episode": global_episode,
                        "episode/trial_number": trial,
                        "episode/episode_in_trial": episode,
                    }
                    if track_successes:
                        episode_log.update({
                            "episode/percentage_of_successful_envs": ep_success_percentage
                        })
                    episode_log.update({
                        f"episode/{key}": value for key, value in ep_obs_metrics.items()
                    })
                    wandb.log(episode_log)
                    global_episode += 1
                
        # The objective under this formulation is to maximize the expected total discounted reward accumulated during a trial rather than a single episode
        # concatenate over time dimension
        print(f"\nTrial {trial + 1}, Episode rewards by episode number:")
        for ep_idx, metrics in enumerate(tr_episode_metrics):
            print(f"  Episode {ep_idx+1}: Mean={metrics['Mean Rewards']:.2f}, Max={metrics['Max Rewards']:.2f}")

        # Metrics per trial
        tr_mean_rewards = [m["Mean Rewards"] for m in tr_episode_metrics]
        tr_max_rewards  = [m["Max Rewards"]  for m in tr_episode_metrics]

        # Don't use the minimum of the episodes in a trial, but rather the minimum mean of the entire trial
        # Standard deviation between episode means is more meaningful as well
        trial_metrics = {
            "Trial Mean Reward": np.mean(tr_mean_rewards),
            "Trial Max Reward":  np.max(tr_max_rewards),
            "Trial Min Reward":  np.min(tr_mean_rewards),
            "Trial Std Reward":  np.std(tr_mean_rewards),
        }

        # Extract all episode metrics from trial and concatenate for further processing
        tr_obs = torch.cat(tr_obs, dim=1).to(device)
        tr_actions = torch.cat(tr_actions, dim=1).to(device)
        tr_rewards = torch.cat(tr_rewards, dim=1).to(device)
        tr_next_obs = torch.cat(tr_next_obs, dim=1).to(device)
        tr_terminateds = torch.cat(tr_terminateds, dim=1).to(device)
        tr_truncateds = torch.cat(tr_truncateds, dim=1).to(device)
        tr_infos = [info for ep_infos in tr_infos for info in ep_infos]
        tr_old_log_probs = torch.cat(tr_old_log_probs, dim=1).to(device)
        tr_network_inputs = torch.cat(tr_network_inputs, dim=1).to(device)

        # Assert that tensors have been concatenated properly
        assert tr_obs.ndim == 3, tr_obs.shape
        N, T, D = tr_obs.shape
        expected_T = horizon * episodes_per_trial
        assert T == expected_T, f"T={T}, expected {expected_T}"

        # Normalise rewards per task (specific to RL² for ML10, ML45 - may need running normalisation in the future)
        env_means = tr_rewards.mean(axis=1, keepdims=True) # as rewards are (N, T, 1), calculates mean across T per N -> (N, 1, 1)
        rewards_target_mean = 0.1 # Every single task should have a similar scale of rewards around a set mean (value comes from Octavio)
        tr_rewards = (tr_rewards / (env_means + 1e-8)) * rewards_target_mean

        # Use specifically modified GAE for RL² - masking is done differently than in usual PPO 
        tr_advantages, tr_returns = rl2_compute_advantages_and_returns(
            value_network, tr_rewards, gamma, gae_lambda, tr_network_inputs, device
            )
        
        # Use usual PPO network update function but treating the whole trial as if it was one episode
        training_metrics = PPO_update_networks(
            policy, value_network, policy_optimizer, value_optimizer, num_epochs, tr_network_inputs, tr_actions, tr_old_log_probs, tr_advantages,
            tr_returns, True, action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm, tbptt_chunk_size=tbptt_chunk_size
            )
        
        overall_metrics = trial_metrics | training_metrics

        print(f"\nTrial {trial + 1} final metrics")
        for key, value in overall_metrics.items():
            print(f"{key}: {value}")
        print("\n")

        if use_wandb:
            # Log per-trial metrics with "trial/" prefix
            trial_log = {
                "trial/trial_number": trial,
            }
            trial_log.update({
                f"trial/{key}": value for key, value in trial_metrics.items()
            })
            
            # Log training metrics with "training/" prefix
            training_log = {
                f"training/{key}": value for key, value in training_metrics.items()
            }
            
            # Combine and log
            combined_log = {**trial_log, **training_log}
            wandb.log(combined_log)


def rl2_compute_advantages_and_returns(value_network, rewards, gamma, gae_lambda, network_inputs, device):
    
    '''
    Special implementation of GAE computation: dones and terminateds should not be used to mask the GAE computation as we
    are looking to maximise discounted rewards over an entire trial, and masking the terminateds/dones between episodes can break
    the inter-episode learning. Only the advantages and next values at the final timestep of the entire trial have to be zeroed out
    as a signal that the trial has ended. Implemented according to Lucas Lingle's PyTorch RL² implementation.

    Args:
        value_network (GRUValueNetwork): The recurrent value network used to estimate state values.
        rewards (torch.Tensor): Reward tensor of shape (N, T, 1), where N is the number of environments and T is the total trial timesteps.
        gamma (float): Discount factor for future rewards.
        gae_lambda (float): Lambda parameter for Generalised Advantage Estimation (GAE).
        network_inputs (torch.Tensor): Full sequence of policy/value network inputs for the trial, of shape (N, T, input_dim).
        device (torch.device): Device on which computations are performed.

    Returns:
        advantages (torch.Tensor): Computed GAE advantages of shape (N, T, 1), detached from the computation graph.
        returns (torch.Tensor): Computed returns (advantages + values) of shape (N, T, 1), detached from the computation graph.
    '''

    N, T, _ = rewards.shape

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

    advantages = torch.zeros_like(values, device=device)
    gae = torch.zeros(N, device=device)   # scalar per environment
    rewards = rewards.squeeze(-1)        # [N, T] if it was [N, T, 1]

    # Zero-out the final step of the trial to signal trial end, but not anything in between episodes
    next_values[:, -1] = 0.0

    for t in reversed(range(T)):   
        delta = rewards[:, t] + gamma * next_values[:, t] - values[:, t]  # [N]

        # Zero-out GAE computation for last trial episode to signal trial end
        if t == T-1:
            gae = torch.zeros_like(gae, device=device)

        gae = delta + gamma * gae_lambda * gae  # [N]
        advantages[:, t] = gae             # assign [N] to [N, T] column
    
    returns = advantages + values
    
    returns = returns.detach().unsqueeze(-1)
    advantages = advantages.detach().unsqueeze(-1)

    return advantages, returns


def RL2_policy_input_creator(next_obs, prev_action, prev_reward, prev_done, action_type, num_actions, device="cpu"):
    """
    Prepare input for a batch-first recurrent RL² policy (GRU).
    
    All returned tensors have shape [N, T, dim] for batch_first GRU compatibility.
    
    Args:
        next_obs: array or tensor of shape [obs_dim] or [N, T, obs_dim]
        prev_action: array or tensor of shape [act_dim] or [N, T, act_dim]
        prev_reward: array or tensor of shape [] or [N, T]
        prev_done: array or tensor of shape [] or [N, T]
        env: gym environment
        device: torch device
    """
    # Convert obs
    assert action_type in ["discrete", "continuous"], f"action_type is {action_type}, needs to be 'discrete' or 'continuous'"
    obs_t = torch.as_tensor(next_obs, device=device, dtype=torch.float32)
    if obs_t.ndim == 1:
        obs_t = obs_t.unsqueeze(0).unsqueeze(1)  # [1, 1, obs_dim] -> [N=1, T=1, obs_dim]
    elif obs_t.ndim == 2:
        obs_t = obs_t.unsqueeze(1)  # [N, T=1, obs_dim]
    
    #### REWARD ####
    reward_t = torch.as_tensor(prev_reward, device=device, dtype=torch.float32)
    if reward_t.ndim == 0:  # scalar -> single env
        reward_t = reward_t.view(1, 1, 1)
    elif reward_t.ndim == 1:  # [N] -> multi-env
        reward_t = reward_t.unsqueeze(1).unsqueeze(-1)  # [N, 1, 1]
    elif reward_t.ndim == 2:
        reward_t = reward_t.unsqueeze(-1)

    #### DONE ####
    done_t = torch.as_tensor(prev_done, device=device, dtype=torch.float32)
    if done_t.ndim == 0:
        done_t = done_t.view(1, 1, 1)
    elif done_t.ndim == 1:
        done_t = done_t.unsqueeze(1).unsqueeze(-1)  # [N, 1, 1]
    elif done_t.ndim == 2:
        done_t = done_t.unsqueeze(-2)

    if action_type == "discrete":
        action_t = torch.as_tensor(prev_action, device=device)

        # Shape [N,T,1]
        if action_t.ndim == 0:          # scalar
            action_t = action_t.view(1,1,num_actions)

        elif action_t.ndim == 1:  # [N]
            # indices -> convert to one-hot and add time dim
            action_t = action_t.unsqueeze(-1)  # [N,1]
            action_t = F.one_hot(action_t.long(), num_classes=num_actions).float()  # [N,1,num_actions]

        elif action_t.ndim == 2:  # [N, ?]
            if action_t.shape[1] == num_actions:
                # already one-hot, just add time dim
                action_t = action_t.unsqueeze(1)  # [N, 1, num_actions]
            else:
                # indices -> convert to one-hot
                action_t = F.one_hot(action_t.long(), num_classes=num_actions).float()  # [N, 1, num_actions]

    else:
        action_t = torch.as_tensor(prev_action, device=device, dtype=torch.float32)
        if action_t.ndim == 1:
            action_t = action_t.unsqueeze(0).unsqueeze(1)  # [1, 1, act_dim]
        elif action_t.ndim == 2:
            action_t = action_t.unsqueeze(1)  # [N, T=1, act_dim]

    # Concatenate along last dimension
    network_input = torch.cat([obs_t, action_t, reward_t, done_t], dim=-1)  # [N, T, total_dim]
    # T is always 1 in shape (N, T, D) and this T dimension has to be squeezed, as compatible dimensions are handled by the networks themselves
    network_input = network_input.squeeze(1)
    network_input = network_input.to(device)
    return network_input