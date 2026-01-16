import numpy as np
import torch
from RL2.TaskFactory import TaskFactory
from RL2.RecurrentPolicyNetwork import RecurrentPolicyNetwork
from RL2.RecurrentValueNetwork import RecurrentValueNetwork
from gymnasium.vector import VectorEnv
from RL2.PPO import run_policy_in_env
from RL2.utils import process_trial_trajectory
from RL2.PPO import compute_advantages_and_returns
from RL2.PPO import PPO_update_networks
from RL2.utils import determine_action_type
from RL2.utils import build_optimizers
# from RL2.utils import dummy

import torch.nn.functional as F

def RL2_training_loop(
        policy: RecurrentPolicyNetwork, 
        value_network: RecurrentValueNetwork,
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
        # mode: str = "deploy",
        #use_wandb: bool = False,
        #wandb_config: dict = None,
        # save_best: bool = True
        
        # From the paper:
        # "inner Policy is optimized by standard off the shelf algo" (i.e. PPO)
        # "variance reduction of policy gradient with: baseline (RNN with GRU building blocks) and GAE (lambda-averaged-bellman operator)"
):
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
        trial_trajectory_list = []
        for episode in range(episodes_per_trial):
                obs, info = current_env.reset()
                episode_trajectory, ep_obs_metrics  =  run_policy_in_env(policy, current_env, horizon, obs, RL2_policy_input_creator)
                trial_trajectory_list.append(episode_trajectory)
                # The objective under this formulation is to maximize the expected total discounted reward accumulated during a trial rather than a single episode
        #print(F"dummy: {dummy(3)}")
        tr_obs, tr_actions, tr_rewards, tr_next_obs, tr_terminateds, tr_truncateds, tr_infos, tr_old_log_probs, tr_entropies, tr_network_inputs = process_trial_trajectory(trial_trajectory_list, device, action_type)
        assert tr_obs.ndim == 3, tr_obs.shape
        N, T, D = tr_obs.shape
        expected_T = horizon * episodes_per_trial
        assert T == expected_T, f"T={T}, expected {expected_T}"
        print(F"| extracting trial trajectory into trial_xyz's worked")
        tr_advantages, tr_returns = compute_advantages_and_returns(
            value_network,tr_rewards,tr_terminateds, tr_truncateds, tr_obs, tr_actions, 
            tr_next_obs, gamma, gae_lambda,RL2_policy_input_creator, current_env, device)
        print("| computing advantages and returns worked")
        policy_optimizer, value_optimizer = build_optimizers(policy, value_network, 
                     policy_optimizer_args, value_optimizer_args)
        PPO_update_networks(policy, value_network, policy_optimizer, value_optimizer, num_epochs, tr_network_inputs, tr_actions, tr_old_log_probs, tr_advantages,
                            tr_returns, True, action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm)
        






def RL2_policy_input_creator(next_obs, prev_action, prev_reward, prev_done, action_type, num_actions, device=None):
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
    policy_input = torch.cat([obs_t, action_t, reward_t, done_t], dim=-1)  # [N, T, total_dim]
    
    return policy_input


