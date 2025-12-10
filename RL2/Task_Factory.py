import random
from dataclasses import dataclass


@dataclass
class TaskSpec:
    env_ctor: callable
    kwargs: dict
    weight: float = 1.0    # default: uniform task distribution

    def make(self):
        return self.env_ctor(**self.kwargs)
    

class TaskFactory:
    """Samples and constructs tasks for RL^2 training."""
    def __init__(self, task_specs):
        self.task_specs = task_specs

    def sample(self):
        """Return a new environment instance for a random task."""
        weights = [t.weight for t in self.task_specs]
        spec = random.choices(self.task_specs, weights=weights, k=1)[0]
        return spec.make()

    