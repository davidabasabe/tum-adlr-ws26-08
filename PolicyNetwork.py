import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym
import numpy as np

class PolicyNetwork(nn.Module):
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
                 observation_space,
                 action_space: gym.spaces,
                 hidden_layers
    ):
        super().__init__()

        self.mode = "deploy"
        # Inputsize <- depends on observation_space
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
            # TODO: is setting dtype=torch.float32 manually good? (Could also depend on environment but I read that this is standard practice to ensure compatibility)
        elif isinstance(action_space, gym.spaces.Discrete):
            self.action_type = "discrete"
            self.action_size = action_space.n
        elif isinstance( action_space, gym.spaces.MultiDiscrete):
            self.action_type = "multi_discrete"
            self.actor_number = len(action_space.nvec)
            self.action_size = int(action_space.nvec[0])

        else:
            raise NotImplementedError("Action space is neither gym.spaces.Box nor gym.spaces.Discrete nor gym.spaces.MultiDiscrete and thus not supported")
        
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
                "there are no layers with out.features. this is not supported"
            )
        
        last_out_features = last_layer.out_features

        # Output layer
        if self.action_type == "continuous":
            self.action_mean = nn.Linear(last_out_features, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        else:
            self.action_logits = nn.Linear(last_out_features, self.action_size)
    
    def forward(self, obs):
        """
        Forward pass through the network. Primarily used as a subroutine of
        `sample_probabilistic_action` and `get_deterministic_argmax_action`. --> use these for getting an action
        """
        device = next(self.parameters()).device
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
    
        obs = obs.to(device)

        x = self.hidden_net(obs)
        if self.action_type == "continuous":
            mean = self.action_mean(x)
            std = torch.exp(self.log_std)
            return mean, std
        else:
            logits = self.action_logits(x)
            probs = F.softmax(logits, dim=-1)
            return probs
        
    def sample_probabilistic_action(self, states):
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
        """
        actions = []
        log_probs = []
        for state in states:
            device = next(self.parameters()).device
            if not torch.is_tensor(state):
                state = np.array(state, dtype=np.float32) # combine into one NumPy array
                state = torch.from_numpy(state)

            state.to(device)

            if self.action_type == "continuous":
                mean, std = self.forward(state)
                #print("mean returned by policy network:")
                #print(mean)
                dist = Normal(mean, std)
                action = dist.sample()
                #print("sampled action:")
                #print(action)
                log_prob = dist.log_prob(action).sum(dim=-1)
                action = torch.clamp(action, self.action_lowerbounds, self.action_upperbounds) 

                # convert to NumPy for env.step()
                action = action.detach().cpu().numpy()

                log_probs.append(log_prob)
                actions.append(action)
                #print("action after being converted to numpy array:")
                #print(action)

            else: 
                probs = self.forward(state)
                dist = torch.distributions.Categorical(probs=probs)
                action = dist.sample().item()
                log_prob = dist.log_prob(torch.tensor(action, device=device))

                log_probs.append(log_prob.detach())
                actions.append(action)

        actions = np.array(actions)
        log_probs = torch.tensor(log_probs) 

        return actions, log_probs
    
    def get_log_prob(self, state, action):
        device = next(self.parameters()).device
        if not torch.is_tensor(state):
            state = np.array(state, dtype=np.float32)  # combine into one NumPy array
            state = torch.from_numpy(state)
        state = state.to(device)

        if not torch.is_tensor(action):
            action = torch.tensor(action, dtype=torch.float32).to(device)
        else:
            action = action.to(device)

        if self.action_type == "continuous":
            mean, std = self.forward(state)
            dist = Normal(mean, std)
            log_prob = dist.log_prob(action).sum(dim=-1)

        else:
            probs = self.forward(state)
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
            torch.Tensor: Deterministic action tensor
        """

        device = next(self.parameters()).device
        if not torch.is_tensor(observation):
            observation = torch.tensor(observation, dtype=torch.float32)
        observation = observation.to(device)

        # Add batch dimension if single observation
        single_env = False
        if observation.ndim == 1:
            observation = observation.unsqueeze(0)  # shape [1, obs_dim]
            single_env = True
    
        if self.action_type == "continuous":
            mean, _ = self.forward(observation)
            action = torch.clamp(mean, self.action_lowerbounds, self.action_upperbounds)
        else:
            probs = self.forward(observation)
            action = torch.argmax(probs, dim=-1)
    
        # Detach from graph and move to CPU
        action = action.detach().cpu()
    
        # Remove batch dimension for single-env
        if single_env:
            if self.action_type == "continuous":
                return action.squeeze(0)  # returns tensor of shape [action_dim]
            else:
                return action.item()      # returns scalar for discrete action
        return action 

        
    


        