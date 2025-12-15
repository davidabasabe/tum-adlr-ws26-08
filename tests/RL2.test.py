import os
import sys
import torch.nn as nn
import torch

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import metaworld
from RL2.TaskFactory import TaskFactory
from RL2.TaskFactory import TaskSpec
from RL2.RL2 import RL2
from RL2.PolicyNetwork import PolicyNetwork

# prepare MetaWorld ML1
ml1 = metaworld.ML1('pick-place-v3')

task_specs = []
for task in ml1.train_tasks:
    task_specs.append(
        TaskSpec(
            env_ctor=ml1.train_classes['pick-place-v3'],
            kwargs={"render_mode": "None"},
            task=task
        )
    )

factory = TaskFactory(task_specs)
env = factory.sample()


observation_space = env.observation_space
obs_dim = observation_space.shape[0]
print("obs_dim:")
print(obs_dim)

action_space = env.action_space
action_dim = action_space.shape[0]
print("act_dim:")
print(action_dim)

# To Initialize RL2 we need a recursive policy network and a recursive value network
policy_hidden = nn.GRU(
    input_size=obs_dim,
    hidden_size=256,
    num_layers=2,
    batch_first=True
)
print("intitializing policy_hidden as GRU worked")
# testing the policy hidden:
obs, info = env.reset()
hidden_state_0 = torch.zeros(
    policy_hidden.num_layers,  # 2
    1,                          # batch_size = 1
    policy_hidden.hidden_size   # 256
)
# convert obs to a tensor and add batch & sequence dimensions
obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
out, hidden_out = policy_hidden(obs_tensor, hidden_state_0)
print("pass through GRU policy worked")
print("shape of out:")
print(out.shape)

print("initializing a PolicyNetwork...")
policy = PolicyNetwork(observation_space, action_space, policy_hidden, True, 256)
print("policyNetwork Initialization worked")




#metalearner = RL2()
