import torch
import torch.nn as nn
import gymnasium as gym
from RL2.AbstractValueNetwork import AbstractValueNetwork

class FeedForwardValueNetwork(AbstractValueNetwork):

    def __init__(self, #observation_space, 
                 hidden_net,):

        hidden_net_output_size = None
        for last_layer in reversed(list(hidden_net.children())):
            if hasattr(last_layer, "out_features"):
                hidden_net_output_size = last_layer.out_features
                break
        if hidden_net_output_size is None:
            raise ValueError("For a FeedForwardValueNetwork, hidden_net must contain at least one nn.Linear or similar layer with a defined 'out_features' attribute.")
        super().__init__(#observation_space,  
            hidden_net, hidden_net_output_size)


    def architecture_specific_forward(self, obs):
        x = self.hidden_net(obs)
        value = self.value_head(x)
        value = value.squeeze(-1)
        return value