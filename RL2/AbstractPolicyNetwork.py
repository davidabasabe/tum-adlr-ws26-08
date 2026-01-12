import abc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np


class AbstractPolicyNetwork(nn.Module):

    def __init__(self, 
                 #observation_space, 
                 action_space: gym.spaces, hidden_net, hidden_net_output_size):
        super().__init__()
        self.mode = "deploy"
        if isinstance(action_space, gym.spaces.Box):
            self.action_type = "continuous"
            self.action_dimension = action_space.shape[0]
            # Register as buffers so they move with the model
            # Registering a buffer still creates self.action_lowerbounds and self.action_upperbounds!
            self.register_buffer('action_lowerbounds', 
                               torch.tensor(action_space.low, dtype=torch.float32))
            self.register_buffer('action_upperbounds', 
                               torch.tensor(action_space.high, dtype=torch.float32))
        elif isinstance(action_space, gym.spaces.Discrete):
            self.action_type = "discrete"
            self.action_size = action_space.n
        elif isinstance( action_space, gym.spaces.MultiDiscrete):
            self.action_type = "multi_discrete"
            self.actor_number = len(action_space.nvec)
            self.action_size = int(action_space.nvec[0])
        else:
            raise NotImplementedError("Action space is neither gym.spaces.Box nor gym.spaces.Discrete nor gym.spaces.MultiDiscrete and thus not supported")
        self.hidden_net = hidden_net 
        self.hidden_net_output_size = hidden_net_output_size

        # Output_head
        if self.action_type == "continuous":
            self.action_mean_head = nn.Linear(self.hidden_net_output_size, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        elif self.action_type == "discrete":
            self.action_logits_head = nn.Linear(hidden_net_output_size, self.action_size)
        else:
            raise ValueError(f"self.action_type is neither ’continuous’ nor ’discrete’ -> nothing else implemented")
    
    def forward(self, obs):
        """
        returns distribution over actions
        """
        #print(F"Shape/Dim of obs before preprocessing: {obs.shape} and {obs.dim()}")
        obs = self.forward_preprocess(obs)
        return self.architecture_specific_forward(obs)

    def forward_preprocess(self, obs):
        device = next(self.parameters()).device
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
        obs = obs.to(dtype=torch.float32, device=device)
        
        # Handle batch dimension if running single environment step
        original_single = obs.dim() == 1
        if original_single:
            obs = obs.unsqueeze(0)  # (Features) -> (1, Features)

        return obs
    
    

    @abc.abstractmethod
    def architecture_specific_forward(self, obs):
        pass

    
    def sample_probabilistic_action(self, obs):
        """
        Sample an action from the policy and return Gym-ready actions.

        Returns:
            actions: Gym-compatible action (int for discrete, ndarray for continuous)
            log_probs: torch tensor
            entropies: torch tensor
        """
        # Forward pass returns a distribution
        dist = self.forward(obs)

        # Sample actions
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropies = dist.entropy()

        # Continuous action handling
        if self.action_type == "continuous":
            actions = torch.clamp(actions, self.action_lowerbounds, self.action_upperbounds)
            log_probs = log_probs.sum(dim=-1)  # sum over action dimensions

        # --- Detach tensors ---
        if isinstance(actions, torch.Tensor):
            actions = actions.detach()
        log_probs = log_probs.detach()
        entropies = entropies.detach()

    # --- Handle recurrent dimensions (batch, seq_len, action_dim) ---
        if isinstance(actions, torch.Tensor) and actions.ndim == 3 and actions.size(1) == 1:
            actions = actions.squeeze(1)
            log_probs = log_probs.squeeze(1)
            entropies = entropies.squeeze(1)

        # --- Handle batch dimension for single obs ---
        if isinstance(actions, torch.Tensor) and actions.ndim == 2 and actions.size(0) == 1:
            actions = actions.squeeze(0)
            log_probs = log_probs.squeeze(0)
            entropies = entropies.squeeze(0)

        

        

        # --- Convert to Gym-compatible type ---
        if self.action_type == "continuous":
            actions = actions.cpu().numpy() if isinstance(actions, torch.Tensor) else actions
        elif self.action_type == "discrete":
            # actions: torch.Tensor of shape (batch,) or (batch, seq_len=1) etc.
            if isinstance(actions, torch.Tensor):
                actions = actions.squeeze()  # remove extra dims
                actions_np = actions.cpu().numpy()
            else:
                actions_np = np.array(actions)

            # if single environment, return scalar
            if actions_np.ndim == 0 or actions_np.size == 1:
                actions = int(actions_np)
            else:
                # multiple envs: return array of ints
                actions = actions_np.astype(int)
        

        return actions, log_probs, entropies

    def get_log_probs_and_entropies(self, obs, actions):
        device = next(self.parameters()).device
        if not torch.is_tensor(actions):
            if self.action_type == "discrete":
                actions = torch.tensor(actions, dtype=torch.long)
            else:
                actions = torch.tensor(actions, dtype=torch.float32)
        actions = actions.to(device)
        dist = self.forward(obs)
        if self.action_type == "continuous":
            log_probs = dist.log_prob(actions).sum(dim=-1)
            entropies = dist.entropy().sum(dim=-1)
        elif self.action_type == "discrete":
            log_probs = dist.log_prob(actions)
            entropies = dist.entropy()
        else:
            raise ValueError(f"action_type is neither ’continuous’ nor ’discrete’ but {self.action_type} -> not implemented")
        return log_probs, entropies
    
    

    def get_deterministic_argmax_action(self, obs):
        single_env = False
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
            single_env = True
        dist = self.forward(obs)

        # Get deterministic action
        if self.action_type == "continuous":
            action = dist.mean  # Normal distribution's mean
            action = torch.clamp(action, self.action_lowerbounds, self.action_upperbounds)
        else:
            action = torch.argmax(dist.probs, dim=-1)  # Categorical distribution
    
        # postprocessing
        action = action.detach().cpu()
        if single_env:
            if self.action_type == "continuous":
                action_np = action.squeeze(0).numpy()
            else:
                action_np = action.item()
        else:
            action_np = action.numpy()
        
        return action_np
    