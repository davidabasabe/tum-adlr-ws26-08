import os
import sys
import torch
# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from RL2.PPO import run_policy_in_env
from RL2.PPO import compute_advantages_and_returns
from tests.NewNetworkFilesTest import create_test_env_and_networks
num_envs = 5
horizon=3
gamma = 0.9
gae_lambda = 0.9
def test_PPO_functions(network_types=["recurrent", "feedforward" ], action_types=["continuous", "discrete"], environment_modes=["single", "multiple" ]):
    print("TEST FOR PPO IMPLEMENTATION:")
    #print(F"num_envs = {num_envs}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"
)
    
    for action_type in action_types:
        for network_type in network_types:
            for environment_mode in environment_modes:
                print(F"{action_type} + {network_type} + {environment_mode}:")
                policy, value_network, env = create_test_env_and_networks(network_type=network_type, action_type=action_type, environment_mode=environment_mode, should_print=False)
                obs, info = env.reset()
                trajectories = run_policy_in_env(policy=policy, env=env, start_obs=obs, horizon=horizon, network_input_creator=PPO_network_input_creator)
                print(F"run_policy_in_env -> worked\033[92m✔\033[0m")
                advantages, returns = compute_advantages_and_returns(value_network, trajectories, gamma=gamma, gae_lambda=gae_lambda, device=device)
                print(F"compute_advantages_and_returns -> worked\033[92m✔\033[0m")



def PPO_network_input_creator(trajectories, obs):
    return obs   

test_PPO_functions()