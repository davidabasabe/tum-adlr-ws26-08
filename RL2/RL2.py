from Task_Factory import TaskFactory
from PolicyNetwork import PolicyNetwork
from ValueNetwork import ValueNetwork

class RL2():
    def __init__(
            self,
            policy: PolicyNetwork, # policy is represented as Recurrent NN (GRU), can be done with PolicyNetwork
            Value_Network: ValueNetwork, # TODO: somehow it is said that this must also be recurrent
            MDP_factory: TaskFactory,
            trials: int,
            episodes_per_trial: int
            
            # inner Policy is optimized by standard off the shelf algo (i.e. PPO)
            # variance reduction of policy gradient with: baseline (RNN with GRU building blocks) and GAE (lambda-averaged-bellman operator)
    ):
        self.policy = policy
        self.Value_Network = Value_Network
        self.task_sampler = MDP_factory
        self.trials = trials
        self.episodes_per_trial = episodes_per_trial
        
    def train(self):
        # Implementation of the RL^2 meta-training loop goes here
        for trial in range(self.trials):
            # task = env
            env = self.task_sampler.sample()
            for episode in range(self.episodes_per_trial):
                print("KP wie man weitermachen soll")
               


            







        





