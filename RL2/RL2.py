import numpy as np
from RL2.TaskFactory import TaskFactory
from RL2.PolicyNetwork import PolicyNetwork
from RL2.ValueNetwork import ValueNetwork
from RL2.PPO_old import PPO

class RL2():
    def __init__(
            self,
            policy: PolicyNetwork, 
            Value_Network: ValueNetwork, 
            MDP_factory: TaskFactory,
            trials: int,
            episodes_per_trial: int, # in the paper denoted as n
            horizon: int,
            optimizer_args,
            mode: str = "deploy",
            use_wandb: bool = False,
            wandb_config: dict = None,
            save_best: bool = True
            
            # From the paper:
            # "inner Policy is optimized by standard off the shelf algo" (i.e. PPO)
            # "variance reduction of policy gradient with: baseline (RNN with GRU building blocks) and GAE (lambda-averaged-bellman operator)"
    ):
        self.policy = policy
        self.Value_Network = Value_Network
        self.task_sampler = MDP_factory
        self.trials = trials
        self.episodes_per_trial = episodes_per_trial
        self.optimizer_args = optimizer_args
        self.horizon = horizon
        #create Dummy Environment and give it to PPO such that it knows the observation/action_space etc. Do not actually use this env
        dummy_env = self.task_sampler.sample()
        #self.RL_algo = PPO(dummy_env, self.policy, self.Value_Network, mode, use_wandb, wandb_config, save_best)
        self.RL_algo = PPO(env=dummy_env, optimizer_args=self.optimizer_args, initial_policy=self.policy, value_function=self.Value_Network, mode=mode, use_wandb=use_wandb, wandb_config=wandb_config, save_best=save_best)
        
    def train(self, gamma, gae_lambda, iterations):
        for trial in range(self.trials):
            # paper: At the end of an episode the hidden state of a policy is preserved 
            # to the next episode, but not preserved between trials
            policy_hidden_state = self.policy.get_reset_hidden_state()
            value_hidden_state = self.Value_Network.get_reset_hidden_state()
            trial_trajectory_list = []
            # comment: in each trial a new env is sampled according to the distr (is encoded in task_sampler)
            current_env = self.task_sampler.sample()
            # comment: episodes define how often the agent interacts with one environment before sampling a new one
            for episode in range(self.episodes_per_trial):
                obs, info = current_env.reset()
                episode_trajectory, policy_hidden_state  =  self.RL_algo.run_policy_in_env(self.horizon, env=current_env, h_in=policy_hidden_state)
                trial_trajectory_list.append(episode_trajectory)
                # The objective under this formulation is to maximize the expected total discounted reward accumulated during a trial rather than a single episode
            
            # at the end of one trial: Concatenate list into one trial_trajectory -> Needed for value function
            trial_trajectory = {}
            for key in trial_trajectory_list[0].keys():
                trial_trajectory[key] = np.concatenate([ep[key] for ep in trial_trajectory_list], axis=0) # Recheck if concatenation is correct

            values = self.Value_Network.forward(trial_trajectory["obs"], h_in=value_hidden_state)
            # TODO: not completely sure how to compute the next values here:
            # could be done like in normal PPO but maybe this interferes with the hidden_state dynamic
            next_values = np.append(values[1:], 0.0)
            advantages = self.advantage_estimates(trajectories=trial_trajectory, gamma=gamma,
                gae_lambda=gae_lambda,
                values=values,
                next_values=next_values
            )
            value_targets = advantages + values
            #Update Policy and Value function
            self.RL_algo.update_policy(trial_trajectory, advantages, iteration=iterations)  
            self.RL_algo.update_value_network(trial_trajectory, value_targets, iteration=iterations)


                

    
               


            







        





