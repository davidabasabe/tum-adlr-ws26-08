import torch
import numpy as np
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import wandb
# from .AbstractPolicyNetwork import AbstractPolicyNetwork
# from .AbstractValueNetwork import AbstractValueNetwork
# def dummy(x):
#     return x+1
def process_trial_trajectory(trial_trajectory_list, device, action_type):
    """
    Converts a list of episode trajectories into a single trial trajectory
    by concatenating along the time dimension.

    Returns:
        trial_obs, trial_actions, trial_rewards, trial_next_obs,
        trial_terminateds, trial_truncateds, trial_infos,
        trial_old_log_probs, trial_entropies
    """

    obs_list = []
    actions_list = []
    rewards_list = []
    next_obs_list = []
    terminateds_list = []
    truncateds_list = []
    infos_list = []
    old_log_probs_list = []
    network_inputs_list = []
    

    for episode_trajectory in trial_trajectory_list:
        (
            obs,
            actions,
            rewards,
            next_obs,
            terminateds,
            truncateds,
            infos,
            old_log_probs,
            network_inputs
        ) = extract_and_make_tensor(episode_trajectory, device, action_type)

        obs_list.append(obs)
        actions_list.append(actions)
        rewards_list.append(rewards)
        next_obs_list.append(next_obs)
        terminateds_list.append(terminateds)
        truncateds_list.append(truncateds)
        infos_list.append(infos)
        old_log_probs_list.append(old_log_probs)
        network_inputs_list.append(network_inputs)

    # Concatenate along time dimension (dim=1)
    trial_obs = torch.cat(obs_list, dim=1)
    trial_actions = torch.cat(actions_list, dim=1)
    trial_rewards = torch.cat(rewards_list, dim=1)
    trial_next_obs = torch.cat(next_obs_list, dim=1)
    trial_terminateds = torch.cat(terminateds_list, dim=1)
    trial_truncateds = torch.cat(truncateds_list, dim=1)
    trial_old_log_probs = torch.cat(old_log_probs_list, dim=1)
    trial_network_inputs = torch.cat(network_inputs_list, dim=1)  # <- batch-first, T dimension

    # infos are usually a list-of-lists; keep them as-is
    trial_infos = sum(infos_list, [])

    return (
        trial_obs,
        trial_actions,
        trial_rewards,
        trial_next_obs,
        trial_terminateds,
        trial_truncateds,
        trial_infos,
        trial_old_log_probs,
        trial_network_inputs
    )

def log_info_in_wandb(information_dict: dict):
    for key, value in information_dict.items():
        wandb.log()

def extract_and_make_tensor(trajectories, device, action_type: str):
    def to_tensor_and_format(x, device, name, dtype=torch.float32, is_scalar=False):
        # Handle if x is already a list/stack of tensors
        if isinstance(x, list) and len(x) > 0 and isinstance(x[0], torch.Tensor):
            # Convert tensors to CPU numpy arrays first
            x = [item.cpu().numpy() if isinstance(item, torch.Tensor) else item for item in x]

        x = torch.as_tensor(np.stack(x), dtype=dtype, device=device)

        if x.ndim == 1:
            if (is_scalar):  # (T)
                x = x.unsqueeze(0)
                x = x.unsqueeze(-1) # -> (1,T,1)
            else: #(dim)
                x = x.unsqueeze(0).unsqueeze(0)
        elif x.ndim == 2:
            # Either [T, N] (scalar trajectories) or [N, F] (single env)
            if (not is_scalar):
                x = x.unsqueeze(0)  # [T, F] -> [1, T, F]
            else: # (T,N)
                x = x.transpose(0,1) # -> (N,T)
                x = x.unsqueeze(-1) # -> (N,T,1)

        elif x.ndim == 3:
            # Already [T, N, F] -> transpose to [N, T, F]
            x = x.transpose(0, 1)
            
        # elif x.ndim == 4: #Assumption: We are in RL2 and get something with (Episodes_per_trial, N,T,D). We want to concatenate to (N, E*T,D) since i.e. concatenate all the episodes on the time dimension
        #     x = x.transpose(0,1) # -> (N,E,T,D)
        #     N, E, T, D = x.shape
        #     x = x.reshape(N,E*T,D)

        else:
            raise ValueError(f"Unexpected ndim for {name}: {x.ndim}, shape: {x.shape}")
        return x

    # Observations / features
    obs = to_tensor_and_format(trajectories["obs"], device, "obs", dtype=torch.float32, is_scalar=False)
    next_obs = to_tensor_and_format(trajectories["next_obs"], device, "next_obs",  dtype=torch.float32, is_scalar=False)
    if action_type == "continuous":
        actions = to_tensor_and_format(
            trajectories["action"],
            device, "action",
            dtype=torch.float32,
            is_scalar=False
        )
    elif action_type == "discrete":
        actions = to_tensor_and_format(
            trajectories["action"],
            device, "action",
            dtype=torch.long,
            is_scalar=True   # IMPORTANT
        ).squeeze(-1)        # (N,T,1) → (N,T)
    else:
        raise ValueError(f"Unknown action_type: {action_type}")
    #entropies = to_tensor_and_format(trajectories["entropies"], device, dtype=torch.float32, is_scalar=False)

    # Scalars
    rewards = to_tensor_and_format(trajectories["reward"], device, "reward", dtype=torch.float32, is_scalar=True)
    terminateds = to_tensor_and_format(trajectories["terminated"], device, "terminated", dtype=torch.bool, is_scalar=True)
    truncateds = to_tensor_and_format(trajectories["truncated"], device,"truncated",  dtype=torch.bool, is_scalar=True)
    log_probs = to_tensor_and_format(trajectories["log_prob"], device, "log_prob", dtype=torch.float32, is_scalar=True)
    network_inputs = to_tensor_and_format( trajectories["network_inputs"], device, "network_inputs", dtype=torch.float32, is_scalar=False)

    infos = trajectories["info"]

    return obs, actions, rewards, next_obs, terminateds, truncateds, infos, log_probs, network_inputs

def build_optimizers(policy, value_network, 
                     policy_optimizer_args, value_optimizer_args,
                     default_optimizer_cls=torch.optim.AdamW
                     ):
    default_args = {"lr": 3e-4, "weight_decay": 0.0, "betas": (0.9, 0.999),}
    # Merge user args with defaults
    policy_args = default_args.copy()
    if policy_optimizer_args:
        policy_args.update(policy_optimizer_args)
    value_args = default_args.copy()
    if value_optimizer_args:
        value_args.update(value_optimizer_args)
    policy_params = policy.parameters()
    value_params = value_network.parameters()
    policy_optimizer = default_optimizer_cls(policy_params, **policy_args)
    value_optimizer = default_optimizer_cls(value_params, **value_args)
    return policy_optimizer, value_optimizer


def determine_action_type(env):
    if hasattr(env, "single_action_space"):
        act_space = env.single_action_space
    else:
        act_space = env.action_space
    if isinstance(act_space, gym.spaces.Discrete):
        act_type = "discrete"
    elif isinstance(act_space, gym.spaces.Box):
        act_type = "continuous"
    else:
        raise TypeError(F"Unsoppurted action_type, must be discrete or continuous, don't know ho to cast {type(act_space)}")
    return act_type

def discrete_determine_number_of_possible_actions(env):
    space = getattr(env, "single_action_space", env.action_space)

    if isinstance(space, gym.spaces.Discrete):
        return space.n
    elif isinstance(space, gym.spaces.Box):
        return space.shape[0]
    else:
        raise ValueError(f"Unsupported action space: {type(space)}")

def determine_action_number(env):
    """
    Compute action dimension for RL² input using your helper functions.
    
    - Discrete: act_dim = number of possible actions (for one-hot)
    - Continuous: act_dim = Box shape[0]
    """
    act_type = determine_action_type(env)
    
    if act_type == "discrete":
        act_dim = discrete_determine_number_of_possible_actions(env)
    else:  # continuous
        if hasattr(env, "single_action_space"):
            act_dim = env.single_action_space.shape[0]
        else:
            act_dim = env.action_space.shape[0]
    
    return act_dim



