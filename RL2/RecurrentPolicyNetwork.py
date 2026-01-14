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
        super().__init__(action_space, hidden_net, hidden_net_output_size)
        

    def architecture_specific_forward(self, obs):
        # Ensure batch dimension
        if obs.dim() == 2:
            obs = obs.unsqueeze(1)  #(batch, features) -> (batch, seq_len=1, features)
        
        rnn_out, self.hidden_state = self.hidden_net(obs, self.hidden_state)
        x = rnn_out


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
    
    def get_deterministic_argmax_action(self, obs):
        # Forward pass returns a distribution
        dist = self.forward(obs)

        # Get deterministic action
        if self.action_type == "continuous":
            actions = dist.mean  # Normal distribution's mean
            actions = torch.clamp(actions, self.action_lowerbounds, self.action_upperbounds)
        else:
            actions = torch.argmax(dist.probs, dim=-1)  # Categorical distribution
    
        # --- Detach tensors ---
        if isinstance(actions, torch.Tensor):
            actions = actions.detach()
        
        # --- Handle recurrent dimensions (batch, seq_len, action_dim) ---
        if isinstance(actions, torch.Tensor) and actions.ndim == 3 and actions.size(1) == 1:
            actions = actions.squeeze(1)
            

        # --- Handle batch dimension for single obs ---
        if isinstance(actions, torch.Tensor) and actions.ndim == 2 and actions.size(0) == 1:
            actions = actions.squeeze(0)
            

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
        

        return actions

