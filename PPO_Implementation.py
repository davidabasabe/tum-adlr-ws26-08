import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import PolicyNetwork 



class PPO():
    def __init__(
            self,
            env,
            horizon,
            adam_stepsize,  
            iterations, 
            stopping_criterion, 
            mini_batch_size, 
            optimization_epochs,
            initial_policy : PolicyNetwork):
        self.env = env
        self.horizon = horizon
        self.adam_stepsize = adam_stepsize
        self.iterations = iterations
        self.stopping_criterion = stopping_criterion
        self.mini_batch_size = mini_batch_size
        self.optimization_epochs = optimization_epochs
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.adam_stepsize)
        self.policy : PolicyNetwork = initial_policy


    # TODO: think about stopping criterion (probably its better to be able to give one than only regulating via max_iterations)
    
    def train(self):
        for iteration in range(self.iterations):
            advantage_estimates = []
            trajectories = self.run_policy_in_env(self.policy, self.env, self.horizon, self.num_actors)
            advantage_estimates_of_actor = advantage_estimates(trajectories)
            self.update_policy(self.policy, self.optimization_epochs, self.mini_batch_size, self.adam_stepsize) #This corresponds to 'optimize surrogate' and 'theta_old := theta'
             #TODO for later: do we need to be able to give loss as argument?


            #TODO: Can we run actors in parallel?
            #TODO: What about the horizon? It seems pretty critical to make it a very high value
    def run_policy_in_env(environment_name,  horizon, num_actors):
    # Apparently ML1 was not made for vectorized environments -> We will do this here as a for loop (TODO: Optimize it later maybe)
        trajectories = []
        env = gym.vector.make(environment_name, num_envs=num_actors)
        for t in range(horizon):
            actions = [self.policy.]




    def advantage_estimates(trajectory):
        raise(NotImplementedError)

    def update_policy(policy, optimization_epochs, mini_batch_size, adam_stepsize):
        raise(NotImplementedError)


        


