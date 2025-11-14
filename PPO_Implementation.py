def PPO(horizon, adam_stepsize, environment, iterations, stopping_criterion, num_actors, mini_batch_size, optimization_epochs):
    # TODO: think about stopping criterion (probably its better to be able to give one than only regulating via iterations)
    policy = None #Todo
    for iteration in range(iterations):
        advantage_estimates = []
        for actor in range(num_actors):
            trajectory = run_policy_in_env(policy, environment, horizon)
            advantage_estimates_of_actor = advantage_estimates(trajectory)
        update_policy(policy, optimization_epochs, mini_batch_size, adam_stepsize) #This corresponds to optimize surrogate... -> theta_old <- theta #TODO for later: do we need to be able to give loss as argument?


def run_policy_in_env(policy, environment,  adam_stepsize):
    raise(NotImplementedError)


def advantage_estimates(trajectory):
    raise(NotImplementedError)

def update_policy(policy, optimization_epochs, mini_batch_size, adam_stepsize):
    raise(NotImplementedError)



