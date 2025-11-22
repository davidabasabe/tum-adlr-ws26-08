import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import PolicyNetwork 
import ValueNetwork
import numpy as np


class PPO():
    def __init__(
            self,
            env: gym.Env,
            initial_policy : PolicyNetwork,
            value_function : ValueNetwork,
            optimizer_args: dict
            ):
        self.env = env
        self.policy : PolicyNetwork = initial_policy
        self.value_function :ValueNetwork = value_function
        self.adam_stepsize = optimizer_args.get("adam_stepsize", 3e-4)
        self.mini_batch_size = optimizer_args.get("mini_batch_size", 64) # TODO: implement logic for when actors*horizon < batch_size
        self.optimization_epochs = optimizer_args.get("optimization_epochs", 64) 
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.adam_stepsize)
        # TODO: unterscheidung zwischen optimizer args für policy opt und value opt
        


    # TODO: think about stopping criterion (probably its better to be able to give one than only regulating via max_iterations)
    
    def train(self, gamma, gae_lambda, iterations):
        for iteration in range(iterations):
            advantage_estimates = []
            trajectories = self.run_policy_in_env(self.policy, self.env, self.horizon, self.num_actors)
            advantage_estimates_of_actor = advantage_estimates(trajectories, gamma, gae_lambda)
            self.update_policy(self.policy, self.optimization_epochs, self.mini_batch_size, self.adam_stepsize) #This corresponds to 'optimize surrogate' and 'theta_old := theta'
             #TODO for later: do we need to be able to give loss as argument?


            #TODO: Can we run actors in parallel?
            #TODO: What about the horizon? It seems pretty critical to make it a very high value
    
    def run_policy_in_env(self, horizon):
        """
        Returns trajectories and log_probs of the actions taken

        Args:
            int: horizon

        Returns:
            trajectories: list of length horizon of (seven-tuple)
            torch.Tensor: tensor of dim ? with log_probs of actions taken
        """
    # num_actors is encoded in the environment already
        obs, _ = self.env.reset()
        trajectories = []
        log_probs = []
        for t in range(horizon):
            action, log_prob = self.policy.sample_probabilistic_action(obs)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            trajectories.append((obs, reward, action, next_obs, terminated, truncated, info))
            log_probs.append(log_prob)
            if (terminated):
                break
            obs = next_obs
        return trajectories, log_probs





    def advantage_estimates(self, trajectories, gamma, gae_lambda):
        # Convert numpy arrays to torch tensors first
        obs        = torch.from_numpy(np.stack([tr[0] for tr in trajectories])).float()
        rewards    = torch.tensor([tr[1] for tr in trajectories], dtype=torch.float32)
        rewards = rewards.view(-1, 1)  # shape [T,1]
        next_obs   = torch.from_numpy(np.stack([tr[3] for tr in trajectories])).float()
        terminated = torch.tensor([tr[4] for tr in trajectories], dtype=torch.bool)
        V      = self.value_function(obs)          # shape (T,)
        V_next = self.value_function(next_obs)     # shape (T,)
        
        
        # no bootstrap after true terminal transitions
        V_next[terminated] = 0.0
        delta = rewards + gamma * V_next - V
        T = len(trajectories)
        advantages = torch.zeros(T)
        gae = 0.0 #TODO ist das true
        # TODO: prove/check this recursive formulation of the advantages
        for t in reversed(range(T)):
            mask = 1.0 - float(terminated[t])
            gae = delta[t].item() + gamma * gae_lambda * mask * gae  # convert tensor to float
            advantages[t] = gae
        return advantages


    def update_policy(self, advantages, log_probs_theta: torch.Tensor):
        return 42
        

        


