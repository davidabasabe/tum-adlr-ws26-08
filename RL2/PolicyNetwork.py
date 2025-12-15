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
        hidden_net: Core Logic of the PolicyNetwork. Can be Linear (nn.sequential) or recurrent (nn.GRU)
            - The first hidden layer must have `in_features` equal to the observation size (`obs_size`).
            - If it is a nn.sequential: The last hidden layer must have `out_features` but does not have to be equal to action sizes. This is done by the init because of continuous vs. discrete actions
        is_recurrent: should be set to True if the hidden_net is recurrent
        recurrent_hidden_output_size:  does only need to be defined if hidden_net is recurrent. name is self_explanatory, needed to create the last layer that transforms into distr. over actions
    """
    def __init__(self,
                 observation_space,
                 action_space: gym.spaces,
                 hidden_net,
                 is_recurrent: bool = False,
                 recurrent_hidden_output_size: int = None

    ):
        super().__init__()

        self.mode = "deploy"
        # Process action spaces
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
        
        # Validate hidden layers
        #if not hidden_layers or not all(isinstance(layer, nn.Module) for layer in hidden_layers):
        #    raise ValueError("hidden_layers must be a list of nn.Module objects")

        # handle hidden network
        self.hidden_net = hidden_net #nn.Sequential(*hidden_layers)
        self.is_recurrent = is_recurrent
        self.recurrent_hidden_output_size = recurrent_hidden_output_size



        # Determine last layer for output
        if self.is_recurrent:
            # 1. Recurrent: Output size is defined by the fixed hidden_size of the RNN.
            if recurrent_hidden_output_size is None:
                raise ValueError(
                    "If is_recurrent is True, recurrent_hidden_output_size must be provided to define the action head input dimension."
                )
            last_out_features = self.recurrent_hidden_output_size
        else:    
            last_out_features = None
            # Reverse through the layers to find the last one with 'out_features'
            for last_layer in reversed(list(self.hidden_net.children())):
                if hasattr(last_layer, "out_features"):
                    last_out_features = last_layer.out_features
                    break
            if last_out_features is None:
                raise ValueError(
                    "In FF mode, hidden_net must contain at least one nn.Linear or similar layer with a defined 'out_features' attribute."
                )

        if is_recurrent:
            if isinstance(hidden_net, nn.GRU) or isinstance(hidden_net, nn.LSTM):
                self.recurrent_hidden_size = hidden_net.hidden_size
                self.num_layers = hidden_net.num_layers
                self.hidden_type = type(hidden_net)  # store GRU vs LSTM
            else:
                raise ValueError("hidden_net is marked as recurrent but is not a GRU or LSTM")
        else:
            self.recurrent_hidden_size = None
            self.num_layers = None
            self.hidden_type = None


        

        # Output layer
        if self.action_type == "continuous":
            self.action_mean = nn.Linear(last_out_features, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        else:
            self.action_logits = nn.Linear(last_out_features, self.action_size)
    
    
    # not yet tested
    def get_reset_hidden_state(self, batch_size=1, device = "cpu"):
        if not self.is_recurrent:
            return None
        if self.hidden_type == nn.GRU:
            return torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
        elif self.hidden_type == nn.LSTM:
            h = torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
            c = torch.zeros(self.num_layers, batch_size, self.recurrent_hidden_size, device=device)
            return (h, c)

    
    def forward(self, obs, h_in=None, return_final_hidden=False):
        """
        Forward pass through the network. Primarily used as a subroutine of
        `sample_probabilistic_action` and `get_deterministic_argmax_action`. --> use these for getting an action
        """
        device = next(self.parameters()).device
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs)
        obs = obs.to(device)
        
        # Handle batch dimension if running single environment step
        original_single = obs.dim() == 1
        if original_single:
            obs = obs.unsqueeze(0)  # (Features) -> (1, Features)

        # Forward pass through hidden net
        if self.is_recurrent:
            if h_in is None:
                raise ValueError("Hidden state 'h_in' must be provided for recurrent policy networks.")
            
            if return_final_hidden:
                # Process entire sequence: (seq_len, features) -> (1, seq_len, features)
                if obs.dim() == 2:
                    obs = obs.unsqueeze(0)  # (seq_len, features) -> (1, seq_len, features)
                
                rnn_out, h_out = self.hidden_net(obs, h_in)
                x = rnn_out.squeeze(0)  # (seq_len, hidden_dim)
            else:
                # BATCH PROCESSING MODE (standard PPO)
                # Process batch of independent observations
                if obs.dim() == 2:  # (batch, features)
                    obs = obs.unsqueeze(1)  # (batch, 1, features)
                
                rnn_out, h_out = self.hidden_net(obs, h_in)
                x = rnn_out.squeeze(1)  # (batch, hidden_dim)
        else:
            # Feedforward network
            x = self.hidden_net(obs)
            h_out = None

        # Transform to action distribution
        if self.action_type == "continuous":
            mean = self.action_mean(x)
            std = torch.exp(self.log_std)
            if self.is_recurrent and return_final_hidden:
                return mean, std, h_out
            elif self.is_recurrent:
                return mean, std, h_out
            else:
                return mean, std
        else:
            logits = self.action_logits(x)
            probs = F.softmax(logits, dim=-1)
            if self.is_recurrent and return_final_hidden:
                return probs, h_out
            elif self.is_recurrent:
                return probs, h_out
            else:
                return probs
        
    def sample_probabilistic_action(self, states, hidden_state=None):
        """
        Samples an action from the policy distribution and computes its log probability.

        - Continuous: samples from a multivariate Gaussian defined by (mean, std).
        - Discrete: samples from a categorical distribution defined by action probabilities.

        Args:
            state (np.ndarray or torch.Tensor): Observation/state from the environment.
            hidden_state: only needded if policy is recurrent, then needed for the forward pass

        Returns:
            tuple(numpy.array, torch.Tensor):
                - action: sampled action tensor
                - log_prob: log probability of the sampled action
                - entropies: tensor of entropies
        """
        device = next(self.parameters()).device
        if (self.is_recurrent and hidden_state is None):
            raise ValueError("The policy is recurrent but you tried to sample an action without giving a hidden_state as arg -> not possible")
    
        # Convert to tensor
        if not torch.is_tensor(states):
            states = torch.from_numpy(np.array(states, dtype=np.float32))
        states = states.to(device)

        # Ensure batch dimension
        single_state = states.ndim == 1
        if single_state:
            states = states.unsqueeze(0)

        if self.action_type == "continuous":
            if (self.is_recurrent):
                mean, std, h_out = self.forward(states, hidden_state)
            else:
                mean, std = self.forward(states)
            dist = Normal(mean, std)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(dim=-1)  # Sum over action dims
            entropies = dist.entropy()
            actions = torch.clamp(actions, self.action_lowerbounds, self.action_upperbounds)

            actions = actions.detach().cpu().numpy()
            log_probs = log_probs.detach()
            entropies = entropies.detach()

        else:  # discrete
            if (self.is_recurrent):
                probs, h_out = self.forward(states, hidden_state)
            else:
                probs = self.forward(states)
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

        if (self.is_recurrent):
            return actions, log_probs, entropies, h_out
        return actions, log_probs, entropies
    
    def get_log_prob(self, state, action, hidden_state=None):
        device = next(self.parameters()).device
        if not torch.is_tensor(state):
            state = np.array(state, dtype=np.float32)
            state = torch.from_numpy(state)
        state = state.to(device)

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
            if self.is_recurrent:
                mean, std, _ = self.forward(state, hidden_state)
            else:
                mean, std = self.forward(state)
            dist = Normal(mean, std)
            log_prob = dist.log_prob(action).sum(dim=-1)

        else:
            if self.is_recurrent:
                probs, _ = self.forward(state, hidden_state)
            else:
                probs = self.forward(state)
            dist = torch.distributions.Categorical(probs)
            log_prob = dist.log_prob(action)

        return log_prob

    
    def get_deterministic_argmax_action(self, observation, hidden_state=None):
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
            if self.is_recurrent:
                mean, _, h_out = self.forward(observation, hidden_state)
            else:
                mean, _ = self.forward(observation)
            action = torch.clamp(mean, self.action_lowerbounds, self.action_upperbounds)
        else:
            if self.is_recurrent:
                probs, h_out = self.forward(observation, hidden_state)
            else:
                probs = self.forward(observation)
            action = torch.argmax(probs, dim=-1)
    
        action = action.detach().cpu()
    
        if single_env:
            if self.action_type == "continuous":
                action_np = action.squeeze(0).numpy()
            else:
                action_np = action.item()
        else:
            action_np = action.numpy()
        
        if self.is_recurrent:
            return action_np, h_out
        return action_np