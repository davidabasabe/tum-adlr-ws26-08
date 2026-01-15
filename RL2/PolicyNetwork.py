import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np
from abc import ABC, abstractmethod

class BasePolicyNetwork(nn.Module, ABC):
    def __init__(self,
                 action_space: gym.spaces
    ):
        super().__init__()

        self.mode = "deploy"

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
            self.action_dimension = action_space.n
        elif isinstance( action_space, gym.spaces.MultiDiscrete):
            self.action_type = "multi_discrete"
            self.actor_number = len(action_space.nvec)
            self.action_dimension = int(action_space.nvec[0])

        else:
            raise NotImplementedError("Action space is neither gym.spaces.Box nor gym.spaces.Discrete nor gym.spaces.MultiDiscrete and thus not supported")
        

    @abstractmethod
    def forward(self, obs):
        pass

    @abstractmethod
    def sample_probabilistic_action(self, obs):
        pass

    @abstractmethod
    def get_deterministic_argmax_action(self, obs):
        pass

    @abstractmethod
    def get_log_prob(self, obs, action):
        pass

class FeedForwardPolicyNetwork(BasePolicyNetwork):
    """
    Policy network, supporting both continuous (Box) and discrete (Discrete) action spaces.

    Args:
        observation_space (gym.Space): Observation space of the environment.
        action_space (gym.Space): Action space of the environment.
        hidden_layers (list[nn.Module]): List of nn.Module objects representing hidden layers.
            - The first hidden layer must have `in_features` equal to the observation size (`obs_size`).
            - The last hidden layer must have `out_features` but does not have to be equal to action sizes. This is done by the init because of continuous vs. discrete actions
            - Make sure that the intermediate layers have matching dimensions
    """
    def __init__(self,
                 action_space: gym.spaces,
                 hidden_net: nn.Sequential
    ):
        super().__init__(
            action_space=action_space,
        )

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

        # Output layer
        if self.action_type == "continuous":
            self.action_mean = nn.Linear(last_out_features, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        else:
            self.action_logits = nn.Linear(last_out_features, self.action_dimension)
    
    def forward(self, obs):
        """
        Forward pass through the network. Primarily used as a subroutine of
        `sample_probabilistic_action` and `get_deterministic_argmax_action`. --> use these for getting an action
        """
        device = next(self.parameters()).device
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
    
        obs = obs.to(device)

        # Change to distros as outputs
        x = self.hidden_net(obs)
        if self.action_type == "continuous":
            mean = self.action_mean(x)
            std = torch.exp(self.log_std)
            return mean, std
        else:
            logits = self.action_logits(x)
            probs = F.softmax(logits, dim=-1)
            return probs
        
    def sample_probabilistic_action(self, obs):
        
        """
        Samples an action from the policy distribution and computes its log probability.

        - Continuous: samples from a multivariate Gaussian defined by (mean, std).
        - Discrete: samples from a categorical distribution defined by action probabilities.

        Args:
            state (np.ndarray or torch.Tensor): Observation/state from the environment.

        Returns:
            tuple(numpy.array, torch.Tensor):
                - action: sampled action tensor
                - log_prob: log probability of the sampled action
                - entropies: tensor of entropies
        """
        device = next(self.parameters()).device
    
        # Convert to tensor
        if not torch.is_tensor(obs):
            obs = torch.from_numpy(np.array(obs, dtype=np.float32))
        obs = obs.to(device)

        # Ensure batch dimension
        single_state = obs.ndim == 1
        if single_state:
            obs = obs.unsqueeze(0)

        if self.action_type == "continuous":
            mean, std = self.forward(obs)
            dist = Normal(mean, std)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(dim=-1)  # Sum over action dims
            entropies = dist.entropy()
            actions = torch.clamp(actions, self.action_lowerbounds, self.action_upperbounds)

            actions = actions.detach().cpu().numpy()
            log_probs = log_probs.detach()
            entropies = entropies.detach()

        else:  # discrete
            probs = self.forward(obs)
            dist = torch.distributions.Categorical(probs=probs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)
            entropies = dist.entropy()

            actions = actions.detach().cpu().numpy()
            log_probs = log_probs.detach()
            entropies = entropies.detach()

        # Remove batch dimension if single state
        if single_state:
            if self.action_type == "discrete":
                actions = actions[0]
            else:
                actions = actions[0]
            log_probs = log_probs[0]
            entropies = entropies[0]

        return actions, log_probs, entropies
    
    def get_log_prob(self, obs, action):

        device = next(self.parameters()).device
        if not torch.is_tensor(obs):
            obs = np.array(obs, dtype=np.float32)
            obs = torch.from_numpy(obs)
        obs = obs.to(device)

        if not torch.is_tensor(action):
            if self.action_type == "discrete":
                action = torch.tensor(action, dtype=torch.long).to(device)
            else:
                action = torch.tensor(action, dtype=torch.float32).to(device)
        else:
            if self.action_type == "discrete":
                action = action.long().to(device)
            else:
                action = action.to(device)

        if self.action_type == "continuous":
            mean, std = self.forward(obs)
            dist = Normal(mean, std)
            log_prob = dist.log_prob(action).sum(dim=-1)

        else:
            probs = self.forward(obs)
            dist = torch.distributions.Categorical(probs)
            log_prob = dist.log_prob(action)

        return log_prob

    
    def get_deterministic_argmax_action(self, observation):

        """
        Returns the argmax action (for evaluation)

        - Continuous: returns the mean of the Gaussian policy, clamped to action bounds.
        - Discrete: returns the action with highest probability (argmax).

        Args:
            state (np.ndarray or torch.Tensor): Observation/state from the environment.

        Returns:
            numpy array or int: Deterministic action
        """

        device = next(self.parameters()).device
        if not torch.is_tensor(observation):
            observation = torch.tensor(observation, dtype=torch.float32)
        observation = observation.to(device)

        single_env = False
        if observation.ndim == 1:
            observation = observation.unsqueeze(0)
            single_env = True
    
        if self.action_type == "continuous":
            mean, _ = self.forward(observation)
            action = torch.clamp(mean, self.action_lowerbounds, self.action_upperbounds)
        else:
            probs = self.forward(observation)
            action = torch.argmax(probs, dim=-1)
    
        action = action.detach().cpu()
    
        if single_env:
            if self.action_type == "continuous":
                return action.squeeze(0).numpy()
            else:
                return action.item()
        
        return action.numpy()


class GRUPolicyNetwork(BasePolicyNetwork):

    def __init__(self,
                 action_space: gym.spaces,
                 gru_net
    ):
        super().__init__(
            action_space=action_space,
        )

        self.gru_net = gru_net
        gru_out_features = self.gru_net.hidden_size

        # Output layer
        if self.action_type == "continuous":
            self.action_mean = nn.Linear(gru_out_features, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        else:
            self.action_logits = nn.Linear(gru_out_features, self.action_dimension)
    
    def forward(self, obs, h):
        """
        Forward pass for recurrent PPO policy.

        obs: (N, T, D) or (N, 1, D) for single-step
        h: (num_layers, N, hidden_dim)
        """

        device = next(self.parameters()).device
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
        obs = obs.to(device)

        # Pass through GRU
        out, h_new = self.gru_net(obs, h)  # out: (N, T, H)

        # Take last timestep hidden state
        last_out = out[:, -1, :]  # (N, H) In GRU, the last hidden state is the output of the network -> no differentiation between h and output

        # Compute action outputs
        if self.action_type == "continuous":
            mean = self.action_mean(last_out)
            std = torch.exp(self.log_std)
            return mean, std, h_new
        else:
            logits = self.action_logits(last_out)
            probs = F.softmax(logits, dim=-1)
            return probs, h_new
        
    # MUST DETACH H FOR EVERY PPO STEP!!!!
    def sample_probabilistic_action(self, obs, h):
        """
        Samples an action from the policy distribution and computes its log probability.

        - Continuous: samples from a multivariate Gaussian defined by (mean, std).
        - Discrete: samples from a categorical distribution defined by action probabilities.

        Args:
            state (np.ndarray or torch.Tensor): Observation/state from the environment.

        Returns:
            tuple(numpy.array, torch.Tensor):
                - action: sampled action tensor
                - log_prob: log probability of the sampled action
                - entropies: tensor of entropies
        """
        device = next(self.parameters()).device
    
        # Convert to tensor
        if not torch.is_tensor(obs):
            obs = torch.from_numpy(np.array(obs, dtype=np.float32))
        obs = obs.to(device)

        # For a single input
        single_state = False
        if obs.ndim == 1:
            single_state = True
            obs = obs.unsqueeze(0).unsqueeze(1)  # (1, 1, D)
        # For batched inputs, but a single timestep
        elif obs.ndim == 2:
            obs = obs.unsqueeze(1)  # (N, 1, D)

        if self.action_type == "continuous":
            mean, std, h_new = self.forward(obs, h)
            dist = Normal(mean, std)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(dim=-1)  # Sum over action dims
            entropies = dist.entropy()
            actions = torch.clamp(actions, self.action_lowerbounds, self.action_upperbounds)

            actions = actions.detach().cpu().numpy()
            log_probs = log_probs.detach()
            entropies = entropies.detach()

        else:  # discrete
            probs, h_new = self.forward(obs, h)
            dist = torch.distributions.Categorical(probs=probs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)
            entropies = dist.entropy()

            actions = actions.detach().cpu().numpy()
            log_probs = log_probs.detach()
            entropies = entropies.detach()

        # Remove batch dimension if single state
        if single_state:
            if self.action_type == "discrete":
                actions = actions[0]
            else:
                actions = actions[0]
            log_probs = log_probs[0]
            entropies = entropies[0]

        return actions, log_probs, entropies, h_new
    
    def get_log_prob(self, obs, action, h):
        device = next(self.parameters()).device
        if not torch.is_tensor(obs):
            obs = np.array(obs, dtype=np.float32)
            obs = torch.from_numpy(obs)
        obs = obs.to(device)

        if not torch.is_tensor(action):
            if self.action_type == "discrete":
                action = torch.tensor(action, dtype=torch.long).to(device)
            else:
                action = torch.tensor(action, dtype=torch.float32).to(device)
        else:
            if self.action_type == "discrete":
                action = action.long().to(device)
            else:
                action = action.to(device)

        if self.action_type == "continuous":
            mean, std, h_new = self.forward(obs, h)
            dist = Normal(mean, std)
            log_prob = dist.log_prob(action).sum(dim=-1)

        else:
            probs, h_new = self.forward(obs, h)
            dist = torch.distributions.Categorical(probs)
            log_prob = dist.log_prob(action)

        return log_prob, h_new

    
    def get_deterministic_argmax_action(self, observation, h):
        """
        Returns the argmax action (for evaluation)

        - Continuous: returns the mean of the Gaussian policy, clamped to action bounds.
        - Discrete: returns the action with highest probability (argmax).

        Args:
            state (np.ndarray or torch.Tensor): Observation/state from the environment.

        Returns:
            numpy array or int: Deterministic action
        """

        device = next(self.parameters()).device
        if not torch.is_tensor(observation):
            observation = torch.tensor(observation, dtype=torch.float32)
        observation = observation.to(device)

        single_env = False
        if observation.ndim == 1: # (D)
            observation = observation.unsqueeze(0).unsqueeze(1) # (1, 1, D)
            single_env = True
        if observation.ndim == 2: # (N, D)
            observation = observation.unsqueeze(1) # (N, 1, D)
    
        if self.action_type == "continuous":
            mean, std, h_new = self.forward(observation, h)
            action = torch.clamp(mean, self.action_lowerbounds, self.action_upperbounds)
        else:
            probs, h_new = self.forward(observation, h)
            action = torch.argmax(probs, dim=-1)
    
        action = action.detach().cpu()
    
        if single_env:
            if self.action_type == "continuous":
                return action.squeeze(0).numpy(), h_new
            else:
                return action.item(), h_new
        
        return action.numpy(), h_new
    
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