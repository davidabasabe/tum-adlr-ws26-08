import numpy as np
import torch
from RL2.TaskFactory import TaskFactory
from RL2.PolicyNetwork import GRUPolicyNetwork
from RL2.ValueNetwork import GRUValueNetwork
from gymnasium.vector import VectorEnv
import wandb
from RL2.PPO import run_policy_in_env, compute_advantages_and_returns, PPO_update_networks
from RL2.utils import process_trial_trajectory, determine_action_type, build_optimizers, extract_and_make_tensor

# from RL2.utils import dummy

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
        track_successes: bool = False #indicates whether the environment contains a success flag in info and whether we should track it.
        #wandb_config: dict = None,
        # save_best: bool = True
        
        # From the paper:
        # "inner Policy is optimized by standard off the shelf algo" (i.e. PPO)
        # "variance reduction of policy gradient with: baseline (RNN with GRU building blocks) and GAE (lambda-averaged-bellman operator)"
):
    
    policy=policy.to(device)
    value_network=value_network.to(device)

    policy_optimizer, value_optimizer = build_optimizers(policy=policy, value_network=value_network, policy_optimizer_args=policy_optimizer_args, value_optimizer_args=value_optimizer_args)
    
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
        current_env = MDP_sampler.sample()
        action_type = determine_action_type(current_env)
        print(F"algo thinks act_type is {action_type}")
        if isinstance(current_env, VectorEnv):
            batch_size = current_env.num_envs
        else:
            batch_size = 1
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
        tr_mutual_information = []
        prev_network_input = None

        # For debugging purposes
        policy_hidden_states = []

        # Keep a dropout mask for an entire trial
        policy.refresh_dropout_masks(batch_size=batch_size, device=device)

        trial_mi_history = []
        trial_tau_k = None

        for episode in range(episodes_per_trial):
                
                obs, info = current_env.reset()
                episode_trajectory, ep_obs_metrics, trial_mi_history, trial_tau_k = run_policy_in_env(policy, current_env, horizon, obs, RL2_policy_input_creator, prev_network_input=prev_network_input, device=device, mi_history=trial_mi_history, tau_k=trial_tau_k)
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

                with torch.no_grad():
                    # Experiment with rewarding exploring states with higher mutual information
                    mi_reshaped = torch.from_numpy(np.stack(episode_trajectory["mutual_information"], axis=1))

                    # Normalise per env
                    #mi_normalised = normalise_per_env(mi_reshaped).to(device)

                    #mi_bonus = mi_normalised * 0.1
#
                    ## Exp to ensure rewards are only positive, bounded by zero. No extra reward for exploring states with low MI
                    ## but higher reward bonus for exploring states with higher MI, so where model uncertainty is high
                    ## Normalising in order to get 0 bonus for states without any MI gain 
                    #mi_min = mi_reshaped.min(dim=-1, keepdim=True).values
                    #mi_max = mi_reshaped.max(dim=-1, keepdim=True).values
#
                    #mi_bonus = ((mi_reshaped - mi_min) / (mi_max - mi_min + 1e-8)) * 0.1
#
                    #mi_bonus = mi_bonus.unsqueeze(-1)
#
                    ## Calculate cumulative mean
                    #cumsum = ep_rewards.cumsum(dim=1)
                    #_, T, _ = ep_rewards.shape
                    #counts = torch.arange(1, T+1).view(1, T, 1).to(device)
                    #cumulative_mean = cumsum / counts
#
                    ## Create mask: True where rewards are below mean (need exploration)
                    #exploration_mask = ep_rewards < cumulative_mean  # shape: (N, T, 1)
#
                    ## Apply mask to MI bonus
                    #mi_bonus_masked = mi_bonus.to(device) * exploration_mask.to(device)  # shape: (N, T, 1)
#
                    ## Bound mi bonus just in case MI goes up very high
                    ##max_mi_bonus = 3
                    ##mi_bonus = torch.clamp(mi_bonus, max_mi_bonus) 
#
                    ##mi_bonus = (mi_reshaped * 0.1).unsqueeze(-1) # Trying it out with punishing staying in parts with low model uncertainty
                    #mi_bonus = mi_bonus.to(device)

                    #ep_rewards = ep_rewards + mi_bonus

                    #print(f"Mean bonus for MI: {mi_bonus.mean()}")   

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
                tr_mutual_information.append(mi_reshaped)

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

                policy_hidden_states.append(policy.get_hidden_state().clone())
                
        for i in range(len(policy_hidden_states) - 1):
            diff = (policy_hidden_states[i] - policy_hidden_states[i + 1]).abs().mean()
            print(f"Hidden state changed by: {diff:.4f} between eps {i + 1} and {i + 2}")
                
                # The objective under this formulation is to maximize the expected total discounted reward accumulated during a trial rather than a single episode

        #tr_obs, tr_actions, tr_rewards, tr_next_obs, tr_terminateds, tr_truncateds, tr_infos, tr_old_log_probs,  tr_network_inputs = process_tr_trajectory(tr_trajectory_list, device, action_type)
        # concatenate over time dimension
        print(f"\nTrial {trial}, Episode rewards by episode number:")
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

        tr_obs = torch.cat(tr_obs, dim=1).to(device)
        tr_actions = torch.cat(tr_actions, dim=1).to(device)
        tr_rewards = torch.cat(tr_rewards, dim=1).to(device)
        tr_next_obs = torch.cat(tr_next_obs, dim=1).to(device)
        tr_terminateds = torch.cat(tr_terminateds, dim=1).to(device)
        tr_truncateds = torch.cat(tr_truncateds, dim=1).to(device)
        tr_infos = [info for ep_infos in tr_infos for info in ep_infos]
        tr_old_log_probs = torch.cat(tr_old_log_probs, dim=1).to(device)
        tr_network_inputs = torch.cat(tr_network_inputs, dim=1).to(device)
        tr_mutual_information = torch.cat(tr_mutual_information, dim=1).to(device)
        assert tr_obs.ndim == 3, tr_obs.shape
        N, T, D = tr_obs.shape
        expected_T = horizon * episodes_per_trial
        assert T == expected_T, f"T={T}, expected {expected_T}"
        print(F"| extracting trial trajectory into trial_xyz's worked")

        # Normalise rewards per task (specific to RL² for ML10, ML45 - may need running normalisation in the future)
        env_means = tr_rewards.mean(axis=1, keepdims=True) # as rewards are (N, T, 1), calculates mean across T per N -> (N, 1, 1)
        rewards_target_mean = 0.1 # Every single task should have a similar scale of rewards around a set mean (value comes from Octavio)
        tr_rewards = (tr_rewards / (env_means + 1e-8)) * rewards_target_mean

        #with torch.no_grad():
        #    # Compute mean and std per task (per env across timesteps)
        #    tr_mi_mean = tr_mutual_information.mean(dim=1, keepdim=True)  # (N, 1)
        #    tr_mi_std = tr_mutual_information.std(dim=1, keepdim=True)    # (N, 1)
#
        #    tr_mi_normalised = (tr_mutual_information - tr_mi_mean) / (tr_mi_std + 1e-8)

            # Exponential annealing to encourage exploration at the beginning and then no rewards later to ecnourage exploitation
            #beta = 0.99
            #exp_beta = beta ** torch.arange(T, dtype=torch.float32).unsqueeze(0)  # (1, T)

            # Weight MI exploration bonus with exponentially decaying weights
            #tr_mi_bonus = tr_mi_normalised * exp_beta.to(device) * 0.01

            # Add MI reward bonus to normal trajectory rewards
            #tr_rewards = tr_rewards + tr_mi_bonus.unsqueeze(-1).to(device)
        

        tr_advantages, tr_returns = rl2_compute_advantages_and_returns(
            value_network, tr_rewards, gamma, gae_lambda, tr_network_inputs, device
            )
        print("| computing advantages and returns worked")
        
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

    print(f"Values - min: {values.min():.2f}, max: {values.max():.2f}, mean: {values.mean():.2f}")
    print(f"Next values - min: {next_values.min():.2f}, max: {next_values.max():.2f}")
    print(f"Rewards - min: {rewards.min():.2f}, max: {rewards.max():.2f}, mean: {rewards.mean():.2f}")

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

    print(
        returns.mean(), returns.std(),
        values.mean(), values.std()
    )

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

    #print(F"What the algo computed to be the number of actions: {num_actions}")
    if action_type == "discrete":
        action_t = torch.as_tensor(prev_action, device=device)
        #print(F"shape of action_t: {action_t.shape}")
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
    #print(obs_t.shape, action_t.shape, reward_t.shape, done_t.shape)
    network_input = torch.cat([obs_t, action_t, reward_t, done_t], dim=-1)  # [N, T, total_dim]
    # T is always 1 and this breaks later stuff
    network_input = network_input.squeeze(1)
    network_input = network_input.to(device)
    #print(F"network_input shape = {network_input.shape}")
    return network_input


