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



