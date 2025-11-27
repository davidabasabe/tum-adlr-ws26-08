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
        hidden_layers (list[nn.Module]): List of nn.Module objects representing hidden layers.
            - The first hidden layer must have `in_features` equal to the observation size (`obs_size`).
            - The last hidden layer must have `out_features`, but no size restriction, the class then adds one layer which has outputsize 0f 1, representing the value
            - Make sure that the intermediate layers have matching dimensions
    """
    def __init__(self,
                 observation_space,
                 hidden_layers
    ):
        super().__init__()

        # Inputsize <- depends on observation_space
        self.obs_size = observation_space.shape[0]
        
        # Validate hidden layers
        if not hidden_layers or not all(isinstance(layer, nn.Module) for layer in hidden_layers):
            raise ValueError("hidden_layers must be a list of nn.Module objects")

        # Build hidden network
        self.hidden_net = nn.Sequential(*hidden_layers)

        # Determine last layer for output
        last_layer_index = -1
        last_layer = hidden_layers[last_layer_index]
        while (not hasattr(last_layer, "out_features")):
            last_layer_index -= 1
            last_layer = hidden_layers[last_layer_index]


        # Ensure last layer has out_features (i.e., can connect to action layer)
        if not hasattr(last_layer, "out_features"):
            raise ValueError(
                "The last hidden layer must have 'out_features' attribute (because it should represent a distribution over actions"
                " e.g., it should be an nn.Linear layer)"
            )
        
        last_out_features = last_layer.out_features
        self.value_head = nn.Linear(last_out_features, 1)


    def forward(self, obs):
        device = next(self.parameters()).device
        if not torch.is_tensor(obs):
            obs = np.array(obs, dtype=np.float32)  # combine into one NumPy array
            obs = torch.from_numpy(obs)
        obs = obs.to(device)
        x = self.hidden_net(obs)
        return self.value_head(x)

        
    
    
        
   
    
   
        
    


        