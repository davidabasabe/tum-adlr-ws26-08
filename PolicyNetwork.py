import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import gymnasium as gym

class PolicyNetwork(nn.Module):
    def __init__(self,
                 observation_space,
                 action_space,
                 hidden_layers
    ):
        super().__init__()

        # Inputsize <- depends on action_space
        self.obs_size = observation_space.shape[0]

        if isinstance(action_space, gym.spaces.Box):
            self.action_type = "continuous"
            self.action_dimension = action_space.shape[0]
            self.action_lowerbounds = torch.tensor(action_space.low, dtype=torch.float32)
            self.action_upperbounds = torch.tensor(action_space.high, dtype=torch.float32)
            # TODO: is setting dtype=torch.float32 manually good? (Could also depend on environment but I read that this is standard practice to ensure compatibility)
        elif isinstance(action_space, gym.spaces.Discrete):
            self.action_type = "discrete"
            self.action_size = action_space.n
        else:
            raise NotImplementedError("Action space is neither gym.spaces.Box nor gym.spaces.Discrete and thus not supported")
        
        # Validate hidden layers
        if not hidden_layers or not all(isinstance(layer, nn.Module) for layer in hidden_layers):
            raise ValueError("hidden_layers must be a list of nn.Module objects")

        # Build hidden network
        self.hidden_net = nn.Sequential(*hidden_layers)

        # Determine last layer for output
        last_layer = hidden_layers[-1]

        # Ensure last layer has out_features (i.e., can connect to action layer)
        if not hasattr(last_layer, "out_features"):
            raise ValueError(
                "The last hidden layer must have 'out_features' attribute (because it should represent a distribution over actions"
                " e.g., it should be an nn.Linear layer)"
            )
        
        last_out_features = last_layer.out_features

        # Output layer
        if self.action_type == "continuous":
            self.action_mean = nn.Linear(last_out_features, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        else:
            self.action_logits = nn.Linear(last_out_features, self.action_size)
    
    def forward(self, obs):
        x = self.hidden_net(obs)
        if self.action_type == "continuous":
            mean = self.action_mean(x)
            std = torch.exp(self.log_std)
            return mean, std
        else:
            logits = self.action_logits(x)
            probs = F.softmax(logits, dim=-1)
            return probs
        
    def sample_probabilistic_action(self, state):
        if not torch.is_tensor(state):
            state = torch.tensor(state, dtype=torch.float32)

        if self.action_type == "continuous":
            mean, std = self.forward(state)
            dist = Normal(mean, std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1)
            action = torch.clamp(action, self.action_lowerbounds, self.action_upperbounds)
        else:
            probs = self.forward(state)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action, log_prob
    
    def get_deterministic_argmax_action(self, state):
        if not torch.is_tensor(state):
            state = torch.tensor(state, dtype=torch.float32)

        if self.action_type == "continuous":
            mean, _ = self.forward(state)
            return torch.clamp(mean, self.action_lowerbounds, self.action_upperbounds)
        else:
            probs = self.forward(state)
            return torch.argmax(probs, dim=-1)

        
    


        