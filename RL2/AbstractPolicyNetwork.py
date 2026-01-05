import abc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np


class AbstractPolicyNetwork(nn.Module):

    def __init__(self, observation_space, action_space: gym.spaces, hidden_net, hidden_net_output_size):
        super().__init__()
        self.mode = "deploy"
        self.obs_size = observation_space.shape[0]
        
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
            self.action_mean_head = nn.Linear(last_out_features, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        elif self.action_type == "discrete":
            self.action_logits_head = nn.Linear(last_out_features, self.action_size)
        else:
            raise ValueError(f"self.action_type is neither ’continuous’ nor ’discrete’ -> nothing else implemented")
    
    def forward(self, obs):
        """
        returns distribution over actions
        """
        obs = self.forward_preprocess(obs)
        return self.architecture_specific_forward(obs)

    def forward_preprocess(self, obs):
        device = next(self.parameters()).device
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

    
    def sample_probabilistic_action(self, obs):

        # device = next(self.parameters()).device -> maybe not needed? Maybe already at self.device?
        # Forward pass returns a distribution
        dist = self.forward(obs)

        # Sample actions
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropies = dist.entropy()

        # Special handling for continuous actions
        if self.action_type == "continuous":
            actions = torch.clamp(actions, self.action_lowerbounds, self.action_upperbounds)
            log_probs = log_probs.sum(dim=-1)  # sum over action dims

        # Detach and move to CPU
        actions = actions.detach().cpu().numpy()
        log_probs = log_probs.detach()
        entropies = entropies.detach()

        # Remove batch dim if initially got a single observation
        if (np.array(obs).ndim == 1):
            actions = actions[0]
            log_probs = log_probs[0]
            entropies = entropies[0]

        return actions, log_probs, entropies

    def get_log_prob(self, obs, actions):
        device = next(self.parameters()).device
        if not torch.is_tensor(action):
            if self.action_type == "discrete":
                action = torch.tensor(action, dtype=torch.long)
            else:
                action = torch.tensor(action, dtype=torch.float32)
        action = action.to(device)
        dist = self.forward(obs)
        if self.action_type == "continuous":
            log_probs = dist.log_prob(actions).sum(dim=-1)
        elif self.action_type == "discrete":
            log_probs = dist.log_prob(actions)
        else:
            raise ValueError(f"action_type is neither ’continuous’ nor ’discrete’ but {self.action_type} -> not implemented")
        return log_probs

    def get_deterministic_argmax_action(self, obs):
        single_env = False
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
            single_env = True
        dist = self.forward(obs)

        # Get deterministic action
        if self.action_type == "continuous":
            action = dist.mean  # Normal distribution's mean
            action = torch.clamp(action, self.action_lowerbounds, self.action_upperbounds)
        else:
            action = torch.argmax(dist.probs, dim=-1)  # Categorical distribution
    
        # postprocessing
        action = action.detach().cpu()
        if single_env:
            if self.action_type == "continuous":
                action_np = action.squeeze(0).numpy()
            else:
                action_np = action.item()
        else:
            action_np = action.numpy()
        
        return action_np
    