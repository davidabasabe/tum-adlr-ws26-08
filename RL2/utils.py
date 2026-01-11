import torch
import numpy as np
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from .AbstractPolicyNetwork import AbstractPolicyNetwork
from .FeedForwardPolicyNetwork import FeedForwardPolicyNetwork 
from .RecurrentPolicyNetwork import RecurrentPolicyNetwork
from .AbstractValueNetwork import AbstractValueNetwork
from .FeedForwardValueNetwork import FeedForwardValueNetwork
from .RecurrentValueNetwork import RecurrentValueNetwork

def do_wandb_stuff():
    pass

def extract_and_make_tensor(trajectories, device):
    """
    This function exists such that all the numpy arrays only need to be converted once to torch tensors and not several times inside each helper function 
    trivia: uses np.stack instead of np.array for better shape handling
    
    :param trajectories: dictionary that contains everything
    """
    obs = torch.as_tensor(np.stack(trajectories["obs"]), dtype=torch.float32, device=device)
    next_obs = torch.as_tensor(np.stack(trajectories["next_obs"]), dtype=torch.float32, device=device)
    actions = torch.as_tensor(np.stack(trajectories["action"]), dtype=torch.float32, device=device)
    log_probs = torch.as_tensor(np.stack(trajectories["log_prob"]), dtype=torch.float32, device=device)
    rewards = torch.as_tensor(np.stack(trajectories["reward"]),device=device,dtype=torch.float32)
    terminateds = torch.as_tensor(np.stack(trajectories["terminated"]),device=device,dtype=torch.bool)
    truncateds = torch.as_tensor(np.stack(trajectories["truncated"]),device=device,dtype=torch.bool)
    entropies = torch.as_tensor(np.stack(trajectories["entropies"]), dtype=torch.float32, device=device)
    infos = trajectories["info"]

    return obs, actions, rewards, next_obs, terminateds, truncateds, infos, log_probs, entropies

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
    assert isinstance(env, (gym.Env,  AsyncVectorEnv, SyncVectorEnv)), \
    f"Expected env to be gym.Env, SyncVectorEnv, or AsyncVectorEnv, but got {type(env).__name__}"
    assert isinstance(policy, AbstractPolicyNetwork), f"Expected policy to be AbstractPolicyNetwork, but got {type(policy).__name__}"
    assert isinstance(value_network, AbstractValueNetwork), f"Expected value_network to be AbstractValueNetwork, but got {type(value_network).__name__}"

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