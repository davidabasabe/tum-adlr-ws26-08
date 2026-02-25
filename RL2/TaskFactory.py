import random
from dataclasses import dataclass
from typing import Optional
import gymnasium as gym
import wandb
import numpy as np
import torch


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
    def __init__(self, task_specs, num_envs):
        self.task_specs = task_specs
        self.num_envs = num_envs

    def sample(self):
        """
        Return new environment instance(s) with randomly sampled tasks.
        - num_envs=1 -> single env
        - num_envs>1 -> AsyncVectorEnv with multiple tasks, one per env
        """
        weights = [t.weight for t in self.task_specs]
        if self.num_envs == 1:
           spec = random.choices(self.task_specs, weights=weights, k=1)[0]
           return spec.make()
        else:
           specs = random.choices(
               self.task_specs,
               weights=weights,
               k=self.num_envs
           )
    
           env_fns = [
               (lambda spec=spec: spec.make())
               for spec in specs
           ]
    
           return gym.vector.AsyncVectorEnv(env_fns)
    

    ## Outdated and unnecessary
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
