import random
from dataclasses import dataclass
from typing import Optional


@dataclass
class TaskSpec:
    env_ctor: callable
    kwargs: dict
    task: Optional[object] = None   # MetaWorld task
    weight: float = 1.0    # default: uniform task distribution

    def make(self):
        env = self.env_ctor(**self.kwargs)
        if self.task is not None:
            env.set_task(self.task)
        return env
    

class TaskFactory:
    """Samples and constructs tasks for RL^2 training."""
    def __init__(self, task_specs):
        self.task_specs = task_specs

    def sample(self):
        """Return a new environment instance for a random task."""
        weights = [t.weight for t in self.task_specs]
        spec = random.choices(self.task_specs, weights=weights, k=1)[0]
        return spec.make()
    
    def max_obs_dim(self):
        """Return the largest observation dimension among all tasks."""
        max_dim = 0
        max_obs_space = None
        #print("all the obs_dims are:")
        for spec in self.task_specs:
            # Make a temporary env just to check obs_dim
            env = spec.make()
            obs_space = env.observation_space
            obs_dim = obs_space.shape[0]
            #print(obs_dim)
            if obs_dim > max_dim:
                max_dim = obs_dim
                max_obs_space = obs_space
        return max_dim, max_obs_space

    