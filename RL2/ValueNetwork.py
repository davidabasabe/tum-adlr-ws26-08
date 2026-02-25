import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np
from abc import ABC, abstractmethod

class BaseValueNetwork(nn.Module, ABC):

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(self, obs):
        pass
        

class FeedForwardValueNetwork(BaseValueNetwork):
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
                 hidden_net: nn.Sequential
    ):
        super().__init__()

        # Validate hidden layers
        if not hidden_net or not all(isinstance(layer, nn.Module) for layer in hidden_net):
            raise ValueError("hidden_layers must be a list of nn.Module objects")

        # Build hidden network
        self.hidden_net = hidden_net
        hidden_layers_list = list(hidden_net)

        # Determine last layer for output
        last_layer = None
        for layer in reversed(hidden_layers_list):
            if hasattr(layer, "out_features"):
                last_layer = layer
                break
            
        if last_layer is None:
            raise ValueError(
                "There are no layers with out_features. This is not supported."
            )

        last_out_features = last_layer.out_features
        self.value_head = nn.Linear(last_out_features, 1)

    def forward(self, obs):
        """
        Forward pass through the feedforward value network.

        Args:
            obs (np.ndarray or torch.Tensor): Observation input of shape (D,) or (N, D).

        Returns:
            torch.Tensor: Predicted scalar value(s) of shape (N, 1).
        """
        device = next(self.parameters()).device
        if not torch.is_tensor(obs):
            obs = np.array(obs, dtype=np.float32)  # combine into one NumPy array
            obs = torch.from_numpy(obs)
        obs = obs.to(device)
        x = self.hidden_net(obs)
        return self.value_head(x)
    
class GRUValueNetwork(BaseValueNetwork):

    def __init__(self, gru_net, use_layer_norm=True):
        super().__init__()

        # Build hidden network
        self.gru_net = gru_net
        gru_out_size = self.gru_net.hidden_size

        # Add Layer Normalization if wanted
        self.use_layer_norm = use_layer_norm
        if self.use_layer_norm:
            self.layer_norm = nn.LayerNorm(gru_out_size)

        for name, param in self.gru_net.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)

        self.value_head = nn.Sequential(
                    self.layer_init(nn.Linear(gru_out_size, 512)),
                    nn.Tanh(),
                    self.layer_init(nn.Linear(512, 1), std=1.0),
                )

        self.hidden_state = None

    def set_hidden_state(self, hidden_state):
        """
        Manually sets the GRU hidden state.

        Args:
            hidden_state (torch.Tensor): Hidden state tensor of shape (num_layers, N, hidden_size).
        """
        self.hidden_state = hidden_state

    def get_hidden_state(self):
        """
        Returns the current GRU hidden state.

        Returns:
            torch.Tensor or None: Current hidden state of shape (num_layers, N, hidden_size),
                or None if not yet initialised.
        """
        return self.hidden_state

    def forward(self, obs):
        """
        GRU-based value network forward.

        Args:
            obs (np.ndarray or torch.Tensor): Input of shape (N, T, D), (N, D) for a batched
                single step, or (D,) for a single observation.

        Returns:
            torch.Tensor: Predicted scalar values of shape (N, T).
        """
        device = next(self.parameters()).device
    

        # Convert to tensor
        if not torch.is_tensor(obs):
            obs = np.array(obs, dtype=np.float32)
            obs = torch.from_numpy(obs)
        obs = obs.to(device)

        # Ensure 3D: (N, T, D)
        if obs.ndim == 1:  # assumption (D)
            obs = obs.unsqueeze(0).unsqueeze(1)  # (1, 1, D)
        elif obs.ndim == 2:  # batch of single-step (N,D)
            obs = obs.unsqueeze(1)  # (N, 1, D)

        # Pass through GRU
        out, self.hidden_state = self.gru_net(obs, self.hidden_state)  # out: (N, T, hidden_size)

        # Apply Layer Normalization if wanted
        if self.use_layer_norm:
            out = self.layer_norm(out)  # Normalize along the hidden_size dimension

        # FC layer handles GRU output
        value = self.value_head(out)
        value = value.squeeze(-1) # values are scalar: (N,T,1) -> (N,T)
        return value
    
    def init_hidden_state(self, batch_size, device=None):
        """
        Initialize the hidden state for a GRU module.

        Args:
            batch_size (int): Number of sequences/environments in the batch.
            device (torch.device, optional): Device for the hidden state tensor.
                                             Defaults to the GRU's parameters device.

        Returns:
            torch.Tensor: Initialized hidden state of shape
                          (num_layers, batch_size, hidden_size)
        """
        if device is None:
            device = next(self.gru_net.parameters()).device

        h0 = torch.zeros(self.gru_net.num_layers, batch_size, self.gru_net.hidden_size, device=device)
        return h0
    
    def reset_hidden_state(self, batch_size, device=None):
        """
        Resets the hidden state to zeros.

        Args:
            batch_size (int): Number of sequences/environments in the batch.
            device (torch.device, optional): Device for the hidden state tensor.
                Defaults to the GRU's parameters device.
        """
        self.hidden_state = self.init_hidden_state(batch_size=batch_size, device=device)

    def detach_hidden_state(self):
        """Detach hidden state from computation graph for truncated BPTT"""
        if self.hidden_state is not None:
            self.hidden_state = self.hidden_state.detach()

    def layer_init(self, layer, std=np.sqrt(2), bias_const=0.0): # Octavio Pappalardo
        """
        Initialises a linear layer with orthogonal weight initialisation and constant bias.

        Args:
            layer (nn.Linear): The linear layer to initialise.
            std (float): Standard deviation scaling for orthogonal initialisation. Defaults to sqrt(2).
            bias_const (float): Constant value to initialise biases to. Defaults to 0.0.

        Returns:
            nn.Linear: The initialised layer.
        """
        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer


class EncoderGRUValueNetwork(GRUValueNetwork):
    def __init__(self, gru_net, encoder, obs_dim, use_layer_norm=True):
        super().__init__(gru_net=gru_net, use_layer_norm=use_layer_norm)
        self.encoder = encoder
        self.obs_dim = obs_dim

    def forward(self, network_inputs):
        """
        Forward pass that encodes the observation component of the network input before
        passing it to the parent GRU value network. Assumes network inputs follow the RL²
        concatenation format: [obs, action, reward, done].

        Args:
            network_inputs (np.ndarray or torch.Tensor): Combined input tensor of shape
                (N, T, obs_dim + meta_dim), where meta_dim = action_dimension + 2 (reward and done).

        Returns:
            torch.Tensor: Predicted scalar values of shape (N, T).
        """
        device = next(self.parameters()).device
        if not torch.is_tensor(network_inputs):
            network_inputs = np.array(network_inputs, dtype=np.float32)  # combine into one NumPy array
            network_inputs = torch.from_numpy(network_inputs)
        network_inputs = network_inputs.to(device)

        # Assumption: Network Inputs is a concatenation in the RL2_network_input_creator style
        # Extract the components
        # We take everything up to obs_dim as the observation
        obs = network_inputs[..., :self.obs_dim]
        meta = network_inputs[..., self.obs_dim:] # action, reward, done
        
        # Encode the observation
        encoded_obs = self.encoder(obs)
        
        # Re-concatenate
        # new_input shape: [N, (encoded_dim + meta_dim)]
        network_inputs_with_encoded_obs = torch.cat([encoded_obs, meta], dim=-1)
        # Pass to the GRU logic in the parent class
        return super().forward(network_inputs_with_encoded_obs)