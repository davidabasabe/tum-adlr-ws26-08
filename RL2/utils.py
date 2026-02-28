import torch
import numpy as np
import gymnasium as gym

def extract_and_make_tensor(trajectories, device, action_type: str):
    '''
    Converts a raw trajectory dictionary (collected by run_policy_in_env) into properly shaped
    and typed tensors ready for use in network updates. All output tensors follow the (N, T, D)
    convention, where N is the number of environments, T is the number of timesteps, and D is
    the feature dimension. Scalar quantities (rewards, log probs, terminated, truncated) are
    shaped (N, T, 1), discrete actions are shaped (N, T), and continuous actions are (N, T, act_dim).

    Args:
        trajectories (dict): Dictionary of trajectory lists as returned by run_policy_in_env,
            with keys: "obs", "next_obs", "action", "reward", "terminated", "truncated",
            "log_prob", "network_inputs", "info".
        device (torch.device): Device to place the output tensors on.
        action_type (str): Either "discrete" or "continuous", determines action tensor dtype and shape.

    Returns:
        tuple:
            - obs (torch.Tensor): Observations of shape (N, T, obs_dim).
            - actions (torch.Tensor): Actions of shape (N, T) for discrete or (N, T, act_dim) for continuous.
            - rewards (torch.Tensor): Rewards of shape (N, T, 1).
            - next_obs (torch.Tensor): Next observations of shape (N, T, obs_dim).
            - terminateds (torch.Tensor): Terminal flags of shape (N, T, 1), dtype bool.
            - truncateds (torch.Tensor): Truncation flags of shape (N, T, 1), dtype bool.
            - infos (list): Raw info dicts, unchanged from the trajectory buffer.
            - log_probs (torch.Tensor): Log probabilities of shape (N, T, 1).
            - network_inputs (torch.Tensor): Network inputs of shape (N, T+1, input_dim).
    '''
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
    '''
    Constructs AdamW optimizers for the policy and value networks, merging any user-provided
    arguments with sensible defaults. If no optimizer args are provided, both optimizers are
    built with lr=3e-4, weight_decay=0.0, and betas=(0.9, 0.999).

    Args:
        policy (nn.Module): The policy network whose parameters will be optimized.
        value_network (nn.Module): The value network whose parameters will be optimized.
        policy_optimizer_args (dict or None): Keyword arguments to override defaults for the
            policy optimizer (e.g. {"lr": 1e-4}). Pass None to use defaults.
        value_optimizer_args (dict or None): Keyword arguments to override defaults for the
            value optimizer (e.g. {"lr": 1e-4}). Pass None to use defaults.
        default_optimizer_cls (torch.optim.Optimizer): Optimizer class to use for both networks.
            Defaults to torch.optim.AdamW.

    Returns:
        tuple(torch.optim.Optimizer, torch.optim.Optimizer):
            - policy_optimizer: Optimizer for the policy network.
            - value_optimizer: Optimizer for the value network.
    '''
    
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
    '''
    Determines whether the environment's action space is discrete or continuous.
    Handles both vectorised environments (with single_action_space) and standard
    single environments.

    Args:
        env (gym.Env): The environment to inspect. Can be a standard gym.Env or a
            vectorised environment with a single_action_space attribute.

    Returns:
        str: "discrete" for gym.spaces.Discrete action spaces,
             "continuous" for gym.spaces.Box action spaces.
    '''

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
    '''
    Returns the number of actions for the environment's action space.

    - Discrete: returns the number of discrete actions (space.n).
    - Continuous (Box): returns the dimensionality of the action space (space.shape[0]).

    Handles both vectorised environments (with single_action_space) and standard
    single environments.

    Args:
        env (gym.Env): The environment to inspect.

    Returns:
        int: Number of discrete actions or dimensionality of the continuous action space.
    '''
    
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

    Args:
        env (gym.Env): The environment to inspect. Can be a standard gym.Env or a
            vectorised environment with a single_action_space attribute.

    Returns:
        int: Action dimension — number of discrete actions for discrete spaces,
             or action vector length for continuous spaces.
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