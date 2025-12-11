import os
import sys

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import metaworld
from RL2.Task_Factory import TaskSpec

# prepare MetaWorld ML1
ml1 = metaworld.ML1('pick-place-v3')

pick_place_ctor = ml1.train_classes['pick-place-v3']  # this is a class, not an instance

task = TaskSpec(
    env_ctor=pick_place_ctor,
    kwargs={"render_mode": "human"},
)

env = task.make()

observation_space = env.observation_space
obs_dim = observation_space.shape[0]
print("obs_dim:")
print(obs_dim)

