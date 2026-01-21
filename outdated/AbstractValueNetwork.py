import abc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np


class AbstractValueNetwork(nn.Module):

    def __init__(self, #observation_space, 
                 hidden_net, hidden_net_output_size):
        super().__init__()

        # Inputsize <- depends on observation_space
        #self.obs_size = observation_space.shape[0]
        self.hidden_net = hidden_net
        self.hidden_net_output_size = hidden_net_output_size

        # Output Head
        self.value_head = nn.Linear(self.hidden_net_output_size,1)


    def forward(self, obs):
        obs = self.forward_preprocess(obs)
        values = self.architecture_specific_forward(obs)

        # # --- Detach tensors ---
        # if isinstance(values, torch.Tensor):
        #     values = values.detach()
        

        # --- Handle batch dimension for single obs ---
        if isinstance(values, torch.Tensor) and values.ndim == 2 and values.size(0) == 1:
            values = values.squeeze(0)
            

        # --- Handle recurrent dimensions (batch, seq_len, action_dim) ---
        if isinstance(values, torch.Tensor) and values.ndim == 3 and values.size(1) == 1:
            values = values.squeeze(1)
        
        return values

    def forward_preprocess(self, obs):
        device = next(self.parameters()).device
        # Convert to tensor if necessary
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
        obs = obs.to(dtype=torch.float32, device=device)
        # Handle batch dimension 
        if (obs.dim() == 1):
            obs = obs.unsqueeze(0)  # (features) -> (batch_size=1, features) 

        if obs.dim() == 2:
            obs = obs.unsqueeze(1)  # (batch_size, features) -> (batch_size, seq_len=1, features)

        return obs
    
    @abc.abstractmethod
    def architecture_specific_forward(self, obs):
        pass

        