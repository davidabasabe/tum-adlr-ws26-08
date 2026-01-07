import torch
import torch.nn as nn
import gymnasium as gym
from RL2.AbstractValueNetwork import AbstractValueNetwork

class RecurrentValueNetwork(AbstractValueNetwork):

    def __init__(self,
                 observation_space,
                 hidden_net,
                 recurrent_hidden_output_size: int):
        # Check Inputs
        if recurrent_hidden_output_size is None:
                raise ValueError("recurrent_hidden_output_size must be provided to define the action head input dimension.")
        if not (isinstance(hidden_net, nn.GRU) or isinstance(hidden_net, nn.LSTM)):
            TypeError(f"hidden_net for a RecurrentValueNetwork must be nn.GRU, nn.LSTM, got {type(hidden_net).__name__}")
        
        hidden_net_output_size = recurrent_hidden_output_size
        # needed for hidden_state functions
        self.num_layers = hidden_net.num_layers
        self.hidden_type = type(hidden_net)

        super().__init__(observation_space,  hidden_net, hidden_net_output_size)


    def architecture_specific_forward(self, obs):
        x, self.hidden_state = self.hidden_net(obs, self.hidden_state)
        x = x.squeeze(1)  # remove seq_len dimension
        value = self.value_head(x)
        value = value.squeeze(-1)  # (batch,)
        return value
    
    def set_hidden_state(self, hidden_state):
        self.hidden_state = hidden_state

    def get_hidden_state(self):
        return self.hidden_state
    
    def reset_hidden_state(self, batch_size=1, device = "cpu"):
        if self.hidden_type == nn.GRU:
            self.hidden_state =  torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
        elif self.hidden_type == nn.LSTM:
            h = torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
            c = torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
            self.hidden_state = (h, c)

