import torch
import torch.nn as nn
import torch.optim as optim


class PPO():
    def __init__(
            self,
            horizon,
            adam_stepsize, 
            env, 
            iterations, 
            stopping_criterion, 
            num_actors, 
            mini_batch_size, 
            optimization_epochs,
            initial_policy):
        self.env = env
        self.horizon = horizon
        self.adam_stepsize = adam_stepsize
        self.iterations = iterations
        self.num_actors = num_actors
        self.stopping_criterion = stopping_criterion
        self.mini_batch_size = mini_batch_size
        self.optimization_epochs = optimization_epochs
        self.policy = PolicyNetwork(env.observation_space, env.action_space)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.adam_stepsize)
        self.policy = initial_policy


    # TODO: think about stopping criterion (probably its better to be able to give one than only regulating via max_iterations)
    
    def train(self):
        for iteration in range(self.iterations):
            advantage_estimates = []
            for actor in range(self.num_actors):
                trajectory = self.run_policy_in_env(self.policy, self.env, self.horizon)
                advantage_estimates_of_actor = advantage_estimates(trajectory)
            self.update_policy(self.policy, self.optimization_epochs, self.mini_batch_size, self.adam_stepsize) #This corresponds to optimize surrogate... -> theta_old <- theta #TODO for later: do we need to be able to give loss as argument?


    def run_policy_in_env(policy, environment,  adam_stepsize):
        raise(NotImplementedError)


    def advantage_estimates(trajectory):
        raise(NotImplementedError)

    def update_policy(policy, optimization_epochs, mini_batch_size, adam_stepsize):
        raise(NotImplementedError)

class PolicyNetwork():
    def __init__(
            
    ):
        raise(NotImplementedError)
        


