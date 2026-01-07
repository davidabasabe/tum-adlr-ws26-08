import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
from RL2.AbstractPolicyNetwork import AbstractPolicyNetwork

class RecurrentPolicyNetwork(AbstractPolicyNetwork):
    def __init__(self,
                 action_space: gym.spaces,
                 hidden_net,
                 recurrent_hidden_output_size: int):
        if recurrent_hidden_output_size is None:
                raise ValueError("recurrent_hidden_output_size must be provided to define the action head input dimension.")
        if not(isinstance(hidden_net, nn.GRU) or isinstance(hidden_net, nn.LSTM)):
                raise TypeError(f"hidden_net for a RecurrentPolicyNetwork must be nn.GRU, nn.LSTM, got {type(hidden_net).__name__}")
        hidden_net_output_size = recurrent_hidden_output_size
        self.num_layers = hidden_net.num_layers
        self.hidden_type = type(hidden_net)
        self.hidden_net_output_size = hidden_net_output_size
        self.hidden_state = None
        super().__init__( action_space, hidden_net, hidden_net_output_size)
        

    def architecture_specific_forward(self, obs):
        # Ensure batch dimension
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)  #(batch, features) -> (batch, seq_len=1, features)
        
        rnn_out, self.hidden_state = self.hidden_net(obs, self.hidden_state)
        # removing sequence dimension
        x = rnn_out[:, 0, :]  # (batch, hidden_dim)


        if self.action_type == "continuous":
            mean = self.action_mean_head(x)
            std = torch.exp(self.log_std)
            dist = Normal(mean, std)
        elif self.action_type == "discrete":
            logits = self.action_logits_head(x)
            dist = torch.distributions.Categorical(logits=logits)
        else:
            raise ValueError(f"action_type must be 'continuous' or 'discrete', but got '{self.action_type}'")
        
        return dist
    
    def set_hidden_state(self, hidden_state):
        self.hidden_state = hidden_state

    def get_hidden_state(self):
        return self.hidden_state
    
    def reset_hidden_state(self, batch_size: int, device="cpu"):
        """
        Reset the hidden state to zeros for a given batch size.
        """
        if self.hidden_type == nn.GRU:
            self.hidden_state = torch.zeros(
                self.num_layers, batch_size, self.hidden_net_output_size, device=device
            )
        elif self.hidden_type == nn.LSTM:
            h = torch.zeros(self.num_layers, batch_size, self.hidden_net_output_size, device=device)
            c = torch.zeros(self.num_layers, batch_size, self.hidden_net_output_size, device=device)
            self.hidden_state = (h, c)

    def get_resetted_hidden_state(self, batch_size: int, device="cpu"):
        """
        Return a new zero-initialized hidden state for a given batch size.
        """
        if self.hidden_type == nn.GRU:
            return torch.zeros(self.num_layers, batch_size, self.hidden_net_output_size, device=device)
        h = torch.zeros(self.num_layers, batch_size, self.hidden_net_output_size, device=device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_net_output_size, device=device)
        return (h, c)

