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

    @abc.abstractmethod
    def sample_probabilistic_action(self, obs):
        pass

    @abc.abstractmethod
    def get_deterministic_argmax_action(self, obs):
        pass
    