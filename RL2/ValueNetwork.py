import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np

class ValueNetwork(nn.Module):
    """
    Value network, gets an observation and returns a value (that should estimate the future discounted reward expected when starting the policy from that state)

    Args:
        observation_space (gym.Space): Observation space of the environment.
        hidden_net: Core Logic of the PolicyNetwork. Can be Linear (nn.sequential) or recurrent (nn.GRU)
            - The first hidden layer must have `in_features` equal to the observation size (`obs_size`).
            - If it is a nn.sequential: The last hidden layer must have `out_features` but does not have to be equal to action sizes. This is done by the init because of continuous vs. discrete actions
        is_recurrent: should be set to True if the hidden_net is recurrent
        recurrent_hidden_output_size:  does only need to be defined if hidden_net is recurrent. name is self_explanatory, needed to create the last layer that transforms into distr. over actions
    """
    def __init__(self,
                 observation_space,
                 hidden_net,
                 is_recurrent: bool = False,
                 recurrent_hidden_output_size: int = None
    ):
        super().__init__()

        # Inputsize <- depends on observation_space
        self.obs_size = observation_space.shape[0]
        self.is_recurrent = is_recurrent
        self.recurrent_hidden_output_size = recurrent_hidden_output_size
        
        # validate hidden_net
        if not isinstance(hidden_net, (nn.GRU, nn.LSTM, nn.Sequential)):
            raise TypeError(f"FAIL: hidden_net must be nn.GRU, nn.LSTM, or nn.Sequential, got {type(hidden_net).__name__}")
        self.hidden_net = hidden_net

        if self.is_recurrent:
            if isinstance(hidden_net, nn.GRU) or isinstance(hidden_net, nn.LSTM):
                self.recurrent_hidden_size = hidden_net.hidden_size
                self.num_layers = hidden_net.num_layers
                self.hidden_type = type(hidden_net)  # store GRU vs LSTM
            else:
                raise ValueError("hidden_net is marked as recurrent but is not a GRU or LSTM")
        else:
            self.recurrent_hidden_size = None
            self.num_layers = None
            self.hidden_type = None

        # create last layer that has one-dimensional output (the value of the state)
        if self.is_recurrent:
            if self.recurrent_hidden_output_size is None:
                raise ValueError(
                    "If is_recurrent is True, recurrent_hidden_output_size must be provided to define the action head input dimension."
                )
            self.value_head = nn.Linear(self.recurrent_hidden_output_size,1)
        else:    
            last_out_features = None
            for last_layer in reversed(list(self.hidden_net.children())):
                if hasattr(last_layer, "out_features"):
                    last_out_features = last_layer.out_features
                    break
            if last_out_features is None:
                raise ValueError(
                    "In FF mode, hidden_net must contain at least one nn.Linear or similar layer with a defined 'out_features' attribute."
                )
            self.value_head = nn.Linear(last_out_features,1)
        


    def get_reset_hidden_state(self, batch_size=1, device="cpu"):
        if not self.is_recurrent:
            return None
        if self.hidden_type == nn.GRU:
            return torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
        elif self.hidden_type == nn.LSTM:
            h = torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
            c = torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
            return (h, c)


    def forward(self, obs, h_in=None):
        """
        Forward pass through the value network.

        Args:
            obs: tensor of shape (batch_size, obs_dim)
            h: hidden state for recurrent networks (GRU/LSTM), None for feedforward

        Returns:
            value: tensor of shape (batch_size, 1)
            h_next: updated hidden state (None for feedforward)
        """
        device = next(self.parameters()).device

        # Convert to tensor if necessary
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
        obs = obs.to(device)

        # Handle batch dimension for single-step inputs
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)  # (features,) -> (1, features)

        if self.is_recurrent:
            if h_in is None:
                raise ValueError("Hidden state 'h_in' must be provided for recurrent value networks.")

            # RNNs expect (batch, seq_len, features)
            if obs.dim() == 2:  # (batch, features)
                obs = obs.unsqueeze(1)  # (batch, 1, features)

            rnn_out, h_out = self.hidden_net(obs, h_in)
            x = rnn_out.squeeze(1)  # remove seq_len dimension
            value = self.value_head(x)
            return value, h_out

        else:
            x = self.hidden_net(obs)
            value = self.value_head(x)
            return value, None

        
    
    
        
   
    
   
        
    


        