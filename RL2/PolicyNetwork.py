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
    def get_log_prob_and_entropy(self, obs, action):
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

        self.last_out_features = last_layer.out_features

        # Output layer
        if self.action_type == "continuous":
            self.action_mean = nn.Linear(self.last_out_features, self.action_dimension)
            self.log_std = nn.Parameter(torch.zeros(self.action_dimension))
        else:
            self.action_logits = nn.Linear(self.last_out_features, self.action_dimension)
    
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
            dist = Normal(mean, std)
        else:
            logits = self.action_logits(x)
            dist = torch.distributions.Categorical(logits=logits)
        return dist
        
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
        single_state = obs.ndim == 1 #(D,)
        if single_state:
            obs = obs.unsqueeze(0) # -> (N,D)

        # no checking for ndim still works

        if self.action_type == "continuous":
            dist = self.forward(obs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(dim=-1)  # Sum over action dims
            # Change on 19.1.2026: commented next line
            #actions = torch.clamp(actions, self.action_lowerbounds, self.action_upperbounds)

            
        else:  # discrete and multidiscrete
            dist = self.forward(obs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)
            
        actions = actions.detach().cpu().numpy()
        log_probs = log_probs.detach()

        # Remove batch dimension if single state
        if single_state:
            if self.action_type == "discrete":
                actions = actions[0]
            else:
                actions = actions[0]
            log_probs = log_probs[0]

        return actions, log_probs
    
    def get_log_prob_and_entropy(self, obs, action):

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

        dist = self.forward(obs)
        entropy = dist.entropy()

        if self.action_type == "continuous":
            log_prob = dist.log_prob(action).sum(dim=-1)
            entropy = entropy.sum(dim=-1)

        else:
            log_prob = dist.log_prob(action)

        return log_prob, entropy

    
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
        if observation.ndim == 1: # (D,)
            observation = observation.unsqueeze(0) # -> (N,D)
            single_env = True

        dist = self.forward(observation)
        if self.action_type == "continuous": 
            action = torch.clamp(dist.mean, self.action_lowerbounds, self.action_upperbounds)
        else: #(discrete and multidiscrete)
            action = torch.argmax(dist.probs, dim=-1)
    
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
                 gru_net,
                 use_layer_norm=True
    ):
        super().__init__(
            action_space=action_space,
        )

        self.gru_net = gru_net
        gru_out_features = self.gru_net.hidden_size

        # Add Layer Normalization
        self.use_layer_norm = use_layer_norm
        if self.use_layer_norm:
            self.layer_norm = nn.LayerNorm(gru_out_features)

        for name, param in self.gru_net.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)

        #self.encoder_num_hidden = 128 # Octavio
#
        ## Initialise embedding layers (Octavio) -> each layer needs to receive an input augmented with prev rewards and prev dones
        #self.first_input_encoder = nn.Sequential(
        #    self.layer_init(nn.Linear(self.gru_net.input_size, self.encoder_num_hidden - 2)),
        #    nn.ReLU()
        #)
        #
        #self.second_input_encoder = nn.Sequential(
        #    self.layer_init(nn.Linear(self.encoder_num_hidden, self.gru_net.input_size - 2)),
        #    nn.ReLU()
        #)

        # Output layer
        if self.action_type == "continuous":
            #self.action_mean = nn.Linear(gru_out_features, self.action_dimension) #For simple envs like lunar lander

            self.action_mean = nn.Sequential( # Following Octavio's implementation for Metaworld benchmarks, more complicated action head
                self.layer_init(nn.Linear(gru_out_features, 128)),
                nn.Tanh(),
                self.layer_init(nn.Linear(128, 128)),
                nn.Tanh(),
                self.layer_init(nn.Linear(128, self.action_dimension), std=0.01),
            )
            
            #self.log_std=nn.Sequential(
            #    self.layer_init(nn.Linear(gru_out_features, 128)),
            #    nn.Tanh(),
            #    self.layer_init(nn.Linear(128, self.action_dimension), std=0.01) )
            self.log_std=nn.Parameter(torch.zeros(self.action_dimension))
        else:
            # self.action_logits = nn.Linear(gru_out_features, self.action_dimension) Simple envs

            self.action_logits = nn.Sequential( # Following Octavio's implementation for Metaworld benchmarks, more complicated action head
                self.layer_init(nn.Linear(gru_out_features, 128)),
                nn.Tanh(),
                self.layer_init(nn.Linear(128, 128)),
                nn.Tanh(),
                self.layer_init(nn.Linear(128, self.action_dimension), std=0.01),
            )

        self.hidden_state = None

    def set_hidden_state(self, hidden_state):
        self.hidden_state = hidden_state

    def get_hidden_state(self):
        return self.hidden_state
    
    def forward(self, obs):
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
        out, self.hidden_state = self.gru_net(obs, self.hidden_state)  # out: (N, T, H)

        # Apply Layer Normalization
        if self.use_layer_norm:
            out = self.layer_norm(out)  # Normalize along the hidden_size dimension

        # Compute action outputs
        if self.action_type == "continuous":
            mean = self.action_mean(out)
            #std = torch.exp(self.log_std(out))
            std = torch.exp(self.log_std)
            dist = Normal(mean, std)
        else:
            logits = self.action_logits(out)
            dist = torch.distributions.Categorical(logits=logits)
        return dist
        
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

        # For a single input
        single_state = False
        if obs.ndim == 1:
            single_state = True
            obs = obs.unsqueeze(0).unsqueeze(1)  # (1, 1, D)
        # For batched inputs, but a single timestep
        elif obs.ndim == 2:
            obs = obs.unsqueeze(1)  # (N, 1, D)
            if obs.shape[0] == 1:
                single_state = True
        elif obs.ndim == 3 and obs.shape[1] > 1:
            raise ValueError("Sampling an action should have time dimension 1")
        #else: # For (N, T, D) Case (Not useful for sampling 1 action, N, 1, D shape ensured before)
        #    # Only take the last observation for the next prediction and restore (N, 1, D) shape
        #    last_obs = obs[:, -1, :].unsqueeze(1) 

        if self.action_type == "continuous":
            dist = self.forward(obs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions).sum(dim=-1)  # Sum over action dims

        else:  # discrete
            dist = self.forward(obs)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)

        # Forward returns (N, T, D) but action must be (N, D) for env input
        actions = actions.squeeze(1)
        actions = actions.detach().cpu().numpy()

        # Forward returns (N, 1) but action must be (N) for later computations
        log_probs = log_probs.squeeze(1)
        log_probs = log_probs.detach()

        # Remove batch dimension if single state
        if single_state:
            if self.action_type == "discrete":
                actions = actions[0]
            else:
                actions = actions[0]
            log_probs = log_probs[0]

        return actions, log_probs
    
    def get_log_prob_and_entropy(self, obs, action):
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

        dist = self.forward(obs)
        entropy = dist.entropy()
        log_prob = dist.log_prob(action)
        log_prob = log_prob.squeeze(1)
        if self.action_type == "continuous":
            log_prob = log_prob.sum(dim=-1)
            entropy = entropy.sum(dim=-1)

        #else:
        #    log_prob = dist.log_prob(action)

        return log_prob, entropy

    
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
        if observation.ndim == 1: # (D)
            observation = observation.unsqueeze(0).unsqueeze(1) # (1, 1, D)
            single_env = True
        if observation.ndim == 2: # (N, D)
            observation = observation.unsqueeze(1) # (N, 1, D)
            if observation.shape[0] == 1:
                single_env = True
        elif observation.ndim == 3 and observation.shape[1] > 1:
            raise ValueError("Sampling an action should have time dimension 1")
    
        if self.action_type == "continuous":
            dist = self.forward(observation)
            actions = torch.clamp(dist.mean, self.action_lowerbounds, self.action_upperbounds)
        else:
            dist = self.forward(observation)
            actions = torch.argmax(dist.probs, dim=-1)
    
        # Forward returns (N, T, D) but action must be (N, D) for env input
        actions = actions.squeeze(1)
        actions = actions.detach().cpu()
    
        if single_env:
            if self.action_type == "continuous":
                return actions.squeeze(0).numpy()
            else:
                return actions.item()
        
        return actions.numpy()
    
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
        self.hidden_state = self.init_hidden_state(batch_size=batch_size, device=device)

    def detach_hidden_state(self):
        """Detach hidden state from computation graph for truncated BPTT"""
        if self.hidden_state is not None:
            self.hidden_state = self.hidden_state.detach()

    def layer_init(self, layer, std=np.sqrt(2), bias_const=0.0):

        torch.nn.init.orthogonal_(layer.weight, std)
        torch.nn.init.constant_(layer.bias, bias_const)
        return layer
    

class EncoderGRUPolicyNetwork(GRUPolicyNetwork):
    def __init__(self,
                 action_space: gym.spaces,
                 gru_net,
                 encoder,
                 obs_dim,
                 use_layer_norm=True):
        super().__init__(
            gru_net=gru_net,
            use_layer_norm=use_layer_norm,
            action_space=action_space
        )
        # TODO: add assert statement that checks compatibility between output_size of encoder and input_size of policy_network
        self.encoder = encoder
        # 1. Store dimensions for slicing
        self.obs_dim = obs_dim
        self.meta_dim = self.action_dimension + 1 + 1 # +1 reward, +1 done

    def forward(self, network_inputs):
        #Assumption: Network Inputs is a concatenation in the RL2_network_input_creator style
        # 3. Extract the components
        # We take everything up to obs_dim as the observation
        obs = network_inputs[..., :self.obs_dim]
        meta = network_inputs[..., self.obs_dim:] # action, reward, done
        
        # 4. Encode the observation
        encoded_obs = self.encoder(obs)
        
        # 5. Re-concatenate
        # new_input shape: [N, (encoded_dim + meta_dim)]
        network_inputs_with_encoded_obs = torch.cat([encoded_obs, meta], dim=-1)
        
        # 6. Pass to the GRU logic in the parent class
        return super().forward(network_inputs_with_encoded_obs)




        
