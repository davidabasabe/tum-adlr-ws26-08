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
        log_probs = torch.stack(log_probs, dim=0)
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


    def update_policy(self, trajectories, advantages, old_log_probs: torch.Tensor, clip_epsilon=0.2):
        actions = torch.from_numpy(np.stack([tr[2] for tr in trajectories])).float()
        observations = torch.from_numpy(np.stack([tr[0] for tr in trajectories])).float()
        # slice trajectories into batches
        T = len(trajectories)
        indices = torch.randperm(T)

        # optimization loops
        for epoch in range(self.optimization_epochs):
            # iteration over batches
            for start in range(0, T, self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_idx = indices[start:end] 

                # create the batch parts
                obs_mb         = observations[mb_idx]
                
                actions_mb     = actions[mb_idx]
                print("shape of actions: "+str(actions.shape))
                print("shape of old_logp: "+str(old_log_probs.shape))
                old_logp_mb    = old_log_probs[mb_idx]
                advantages_mb  = advantages[mb_idx]
                # compute the actions logprobs under current parameters
                new_logp_mb = self.policy.get_log_prob(obs_mb, actions_mb)

                # compute ratio = exp(old_logprob-current log_prob)
                ratio = torch.exp(old_logp_mb-new_logp_mb)

                # compute unclipped objective
                unclipped_obj = ratio * advantages_mb
                
                # compute clipped objective
                clipped_obj   = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_mb

                # take minimum of them
                objective_array = torch.min(unclipped_obj, clipped_obj)

                # compute loss ('-' is because we want to maximize but we give it as minimization problem to optimizer)
                policy_loss = -objective_array.mean()
                
                # compute gradient and call optimizer step
                self.optimizer.zero_grad()
                policy_loss.backward()
                self.optimizer.step()

        

        


