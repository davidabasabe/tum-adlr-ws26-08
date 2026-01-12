import os
import sys
import torch.nn as nn
import torch

# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import metaworld
from RL2.TaskFactory import TaskFactory
from RL2.TaskFactory import TaskSpec
from RL2.RL2_old import RL2
from RL2.PolicyNetwork import PolicyNetwork
from RL2.ValueNetwork import ValueNetwork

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

obs_dim, observation_space = factory.max_obs_dim()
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
obs, info = env.reset()
hidden_state_0 = torch.zeros(
    policy_hidden.num_layers,  # 2
    1,                          # batch_size = 1
    policy_hidden.hidden_size   # 256
)
obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
out, hidden_out = policy_hidden(obs_tensor, hidden_state_0)
print("pass through GRU policy worked")
print("shape of out:")
print(out.shape)

print("trying to initialize a PolicyNetwork...")
policy = PolicyNetwork(observation_space, action_space, policy_hidden, True, 256)
print("worked")

print("trying to sample an action from PolicyNetwork...")
initial_policy_hidden_state = policy.get_reset_hidden_state()
action = policy.sample_probabilistic_action(obs_tensor, initial_policy_hidden_state)
print("worked")

value_hidden = nn.GRU(
    input_size=obs_dim,
    hidden_size=256,
    num_layers=2,
    batch_first=True
)
print("trying forward pass through value_hidden...")
value_out, value_hidden_out = value_hidden(obs_tensor, hidden_state_0)
print("worked")

print("trying to initialize a ValueNetwork...")
value_function = ValueNetwork(observation_space, value_hidden, is_recurrent=True, recurrent_hidden_output_size=256)
print("worked")
initial_value_hidden_state = value_function.get_reset_hidden_state()
print("trying to do a forward pass through the ValueNetwork...")
value_of_intial_state, hidden_out = value_function.forward(obs_tensor, initial_value_hidden_state)
print("worked")
print("value of initial state is:")
print(value_of_intial_state)

print("starting to initialize RL2...")
trials = 1
episodes_per_trial = 1
horizon = 100
optimizer_args = {
    "epochs": 10,
    "mini_batch_size": 128,
    "adam_stepsize": 3e-4
}
metalearner = RL2(policy, value_function, factory, trials=trials, episodes_per_trial=episodes_per_trial, horizon = horizon, optimizer_args=optimizer_args )
print("worked")

gamma = 0.95
gae_lambda = 0.8
iterations = 1
print("starting to train the meta_learner")
metalearner.train(gamma, gae_lambda, iterations)
print("worked")
