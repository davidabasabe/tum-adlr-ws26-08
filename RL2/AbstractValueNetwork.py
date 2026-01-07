import abc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np


class AbstractValueNetwork(nn.Module):

    def __init__(self, observation_space, hidden_net, hidden_net_output_size):
        super().__init__()

        # Inputsize <- depends on observation_space
        self.obs_size = observation_space.shape[0]
        self.hidden_net = hidden_net
        self.last_out_features = hidden_net_output_size

        # Output Head
        self.value_head = nn.Linear(self.last_out_features,1)


    def forward(self, obs):
        obs = self.forward_preprocess(obs)
        return self.architecture_specific_forward(obs)

    def forward_preprocess(self, obs):
        device = next(self.parameters()).device
        # Convert to tensor if necessary
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
        obs = obs.to(device)
        # Handle batch dimension if running single environment step
        original_single = obs.dim() == 1
        if original_single:
            obs = obs.unsqueeze(0)  # (Features) -> (1, Features)

        return obs
    
    @abc.abstractmethod
    def architecture_specific_forward(self, obs):
        pass

        