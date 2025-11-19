import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import PolicyNetwork 



class PPO():
    def __init__(
            self,
            env: gym.Env,
            initial_policy : PolicyNetwork,
            optimizer_args: dict
            ):
        self.env = env
        self.policy : PolicyNetwork = initial_policy
        self.adam_stepsize = optimizer_args.get("adam_stepsize", 3e-4)
        self.mini_batch_size = optimizer_args.get("mini_batch_size", 64) # TODO: implement logic for when actors*horizon < batch_size
        self.optimization_epochs = optimizer_args.get("optimization_epochs", 64) 
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.adam_stepsize)
        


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
    
    def run_policy_in_env(self, horizon):
    # num_actors is encoded in the environment already
        obs, _ = self.env.reset()
        trajectories = []
        for t in range(horizon):
            action, _ = self.policy.sample_probabilistic_action(obs)
            print("action in PPO_impl:")
            print(action)
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            trajectories.append((obs, reward, action, next_obs))
            if (terminated):
                break
            obs = next_obs
        return trajectories





    def advantage_estimates(trajectory):
        raise(NotImplementedError)

    def update_policy(policy, optimization_epochs, mini_batch_size, adam_stepsize):
        raise(NotImplementedError)


        


