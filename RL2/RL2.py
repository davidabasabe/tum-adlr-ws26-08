

class RL2():
    def __init__(
            inner_policy, # inner policy is represented as Recurrent NN (GRU)
            outer_learner,
            
            # inner Policy is optimized by standard off the shelf algo (i.e. PPO)
            # variance reduction of policy gradient with: baseline (RNN with GRU building blocks) and GAE (lambda-averaged-bellman operator)
    ):
        x = 42

