import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from RL2.AbstractPolicyNetwork import AbstractPolicyNetwork

class FeedForwardPolicyNetwork(AbstractPolicyNetwork):

    def architecture_specific_forward(self, obs):
        x = self.hidden_net(obs)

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
    
    def get_deterministic_argmax_action(self, obs):
        return super().get_deterministic_argmax_action(obs)
    
    def sample_probabilistic_action(self, states):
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
    
        # Convert to tensor
        if not torch.is_tensor(states):
            states = torch.from_numpy(np.array(states, dtype=np.float32))
        states = states.to(device)

        # Ensure batch dimension
        single_state = states.ndim == 1
        if single_state:
            states = states.unsqueeze(0)

        if self.action_type == "continuous":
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

        return actions, log_probs, entropies



