from Task_Factory import TaskFactory
from PolicyNetwork import PolicyNetwork
from ValueNetwork import ValueNetwork
from PPO import PPO

class RL2():
    def __init__(
            self,
            policy: PolicyNetwork, # policy is represented as Recurrent NN (GRU), can be done with PolicyNetwork
            Value_Network: ValueNetwork, # TODO: somehow it is said that this must also be recurrent
            MDP_factory: TaskFactory,
            trials: int,
            episodes_per_trial: int, # often denoted as n
            optimizer_args,
            mode: str = "deploy",
            use_wandb: bool = False,
            wandb_config: dict = None,
            save_best: bool = True
            
            # inner Policy is optimized by standard off the shelf algo (i.e. PPO)
            # variance reduction of policy gradient with: baseline (RNN with GRU building blocks) and GAE (lambda-averaged-bellman operator)
    ):
        self.policy = policy
        self.Value_Network = Value_Network
        self.task_sampler = MDP_factory
        self.trials = trials
        self.episodes_per_trial = episodes_per_trial
        self.optimizer_args = optimizer_args
        #create Dummy Environment and give it to PPO such that it knows the observation/action_space etc. Do not actually use this env
        dummy_env = self.task_sampler.sample()
        self.RL_algo = PPO(dummy_env, self.policy, self.Value_Network, mode, use_wandb, wandb_config, save_best)
        
    def train(self, gamma, gae_lambda, horizon, iterations):
        for trial in range(self.trials):
            env = self.task_sampler.sample()
            for episode in range(self.episodes_per_trial):
                obs, info = env.reset()
                # At the end of an episode the hidden state of a policy is preserved to the next episode, but not preserved between trials
                self.RL_algo.train(gamma, gae_lambda, horizon, iterations)
                
               


            







        





