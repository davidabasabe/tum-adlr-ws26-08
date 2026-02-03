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
        env = self.env_ctor(**self.kwargs, render_mode="rgb_array")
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
        Return new environment instance(s) for a random task.
        - num_envs=1 -> single env
        - num_envs>1 -> AsyncVectorEnv with copies of the same task
        """
        # Sample a single task spec using weights
        weights = [t.weight for t in self.task_specs]
        spec = random.choices(self.task_specs, weights=weights, k=1)[0]

        if self.num_envs == 1:
            return spec.make()
        else:
            # create the same environment multiple times
            env_fns = [lambda spec=spec: spec.make() for _ in range(self.num_envs)]
            return gym.vector.AsyncVectorEnv(env_fns)

        #if self.num_envs == 1:
        #    spec = random.choices(self.task_specs, weights=weights, k=1)[0]
        #    return spec.make()
        #else:
        #    specs = random.choices(
        #        self.task_specs,
        #        weights=weights,
        #        k=self.num_envs
        #    )
    #
        #    env_fns = [
        #        (lambda spec=spec: spec.make())
        #        for spec in specs
        #    ]
    #
        #    return gym.vector.AsyncVectorEnv(env_fns)
    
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

    def record_one_episode(env, policy, device, network_input, max_steps=1000):
        """
        Records one rollout from env using current policy and logs to wandb.
        Works for BOTH single env and vector env (records env 0).
        """
        frames = []

        obs, _ = env.reset()

        done = False
        steps = 0

        while not done and steps < max_steps:
            frame = env.render()
            frames.append(frame)

            with torch.no_grad():
                action = policy.get_deterministic_argmax_action(obs, device=device)

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            steps += 1

        video = np.stack(frames)  # (T, H, W, C)
        video = video.transpose(0, 3, 1, 2)  # wandb expects (T, C, H, W)

        wandb.log({
            "rollout/video": wandb.Video(video, fps=30)
        })

    def make_single_for_video(self):
        weights = [t.weight for t in self.task_specs]
        spec = random.choices(self.task_specs, weights=weights, k=1)[0]
        return spec.make()

