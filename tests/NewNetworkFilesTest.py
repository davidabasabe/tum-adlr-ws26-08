import os
import sys
import torch.nn as nn
import torch
import metaworld
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
import numpy as np
# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from RL2.PolicyNetwork import (
    GRUPolicyNetwork,
    FeedForwardPolicyNetwork
)
from RL2.ValueNetwork import (
    GRUValueNetwork,
    FeedForwardValueNetwork
)
from RL2.utils import determine_action_number
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="pygame.pkgdata")

def make_env(task, ml1):
    def _thunk():
        env = ml1.train_classes['pick-place-v3'](render_mode=None)  # create env
        env.set_task(task)                                           # assign task
        return env
    return _thunk

def test_both_network_types(n_envs, num_steps, network_types=["feedforward", "recurrent"], action_types=["continuous", "discrete"], environment_modes=["multiple", "single"] ):

    """
    Test Policy Networks for all combinations of specified policy types and action types.
    uses 'metaworld.ML1('pick-place-v3')' for continuous and
    gym.make("LunarLander-v3") for discrete

    Args:
        network_types: list of "feedforward" and/or "recurrent"
        action_types: list of "continuous" and/or "discrete"
    """
    print("TEST FOR BOTH NETWORK ARCHITECTURES")
    print(F"num_envs = {n_envs}")
    for environment_mode in environment_modes:
        for action_type in action_types:
            for network_type in network_types:
                print(F"{action_type} + {network_type} + {environment_mode}:")
                policy, value_network, env = create_test_env_and_networks(n_envs, network_type=network_type, action_type=action_type, environment_mode=environment_mode)
                # --- Run the policy some times in the env ---
                obs, info = env.reset()
                if network_type == "recurrent":
                    if environment_mode == "single":
                        h0 = policy.init_hidden_state(batch_size=1)
                        h0_v = value_network.init_hidden_state(batch_size=1)
                    else:
                        h0 = policy.init_hidden_state(batch_size=n_envs)
                        h0_v = value_network.init_hidden_state(batch_size=n_envs)
                with torch.no_grad():
                    for step in range(num_steps):
                        if network_type == "recurrent":
                            action, logprob, entropy, h_new = policy.sample_probabilistic_action(obs, h0)
                            h0 = h_new
                        else:
                            action, logprob, entropy = policy.sample_probabilistic_action(obs)
                        if (step == 0):
                            action_to_print = np.array(action) if isinstance(action, int) else action
                            print(F"| shape of sampled action: {action_to_print.shape}")
                        if network_type == "recurrent":
                            value, hv_new = value_network.forward(obs, h0_v)
                            h0_v = hv_new
                        else:
                            value = value_network.forward(obs)
                        if (step == 0):
                            print(F"| shape of received Value: {value.shape}")
                        obs, reward, terminated, truncated, info = env.step(action)
                print("Loop over sa,pling deterministic actions worked")
                with torch.no_grad():
                    if network_type == "recurrent":
                        action, h_new = policy.get_deterministic_argmax_action(obs, h0)
                    else:
                        action = policy.get_deterministic_argmax_action(obs)
                print("getting deterministic_argmax_action worked")
                next_obs, reward, terminated, truncated, info = env.step(action)
                print("executing this argmax action worked")
                print(F"Worked! \033[92m✔\033[0m")
    
    
    print("\033[92m✔\033[0m")

def create_test_env_and_networks(n_envs, network_type, action_type, environment_mode, forRL2=False, should_print=True):
    assert_valid_types(network_type ,action_type ,environment_mode)
    # --- Generate environment depending on action type and environment_mode ---
    if action_type == "continuous":
        ml1 = metaworld.ML1('pick-place-v3')
        if environment_mode == "single":
            env = ml1.train_classes['pick-place-v3'](render_mode=None)
            task = ml1.train_tasks[0]
            env.set_task(task)
            single_env = env
        else:
            env_fns = [make_env(task, ml1) for task in ml1.train_tasks[:n_envs]]
            env = AsyncVectorEnv(env_fns)
            single_env = ml1.train_classes['pick-place-v3'](render_mode=None)
            single_task = ml1.train_tasks[0]
            single_env.set_task(single_task)
    else:
        if environment_mode == "single":
            env = gym.make("LunarLander-v3")
            single_env = gym.make("LunarLander-v3")
        else:
            single_env = gym.make("LunarLander-v3")
            env = AsyncVectorEnv([lambda: gym.make("LunarLander-v3", continuous=False) for _ in range(n_envs)])

    # --- Print Shapes/Dims that a single env would have ---
    if isinstance(single_env.action_space, gym.spaces.Discrete):
        if(should_print):
            print(F"| Action Dimension of a single env: {single_env.action_space.n}")
    else:
        if(should_print):
            print(F"| Action Shape of a single env: {single_env.action_space.shape}")
            print(F"| Observation Shape of a single env: {single_env.observation_space.shape}")

    # --- Print actual shapes (can be different if vectorized) ---
    obs, _ = env.reset()
    if(should_print):
        print(F"| obs_shape: {obs.shape}")
        print(F"| action_shape: {env.action_space.shape}")


    single_obs_dim = single_env.observation_space.shape[0]
    input_dim = single_obs_dim
    if (forRL2):
        action_number = determine_action_number(single_env)
        input_dim += action_number + 1 + 1 #for prev_reward and prev_done
    single_action_space = single_env.action_space
    # --- Create the architectures depending on network_type ---
    if network_type == "feedforward":
        hidden_dim = 32
        policy_hidden_layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        ]

        policy = FeedForwardPolicyNetwork(
            action_space=single_action_space,
            hidden_net=nn.Sequential(*policy_hidden_layers),
        )

        value_hidden_layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        ]
        value_network = FeedForwardValueNetwork(
            hidden_net=nn.Sequential(*value_hidden_layers)
            )
        
    if network_type == "recurrent":
        recurrent_hidden_output_size = 256
        policy_recurrent_hidden = nn.GRU(
            input_size=input_dim,
            hidden_size=recurrent_hidden_output_size,
            num_layers=2,
            batch_first=True
        )
        policy = GRUPolicyNetwork(single_action_space, policy_recurrent_hidden)
        if environment_mode == "single":
            policy.init_hidden_state(batch_size=1)
        else:
            policy.init_hidden_state(batch_size=n_envs)

        value_recurrent_hidden = nn.GRU(
            input_size=input_dim,
            hidden_size=recurrent_hidden_output_size,
            num_layers=2,
            batch_first=True
        )
        value_network = GRUValueNetwork(gru_net=value_recurrent_hidden)
        if environment_mode == "single":
            value_network.init_hidden_state(batch_size=1)
        else:
            value_network.init_hidden_state(batch_size=n_envs)

    return policy, value_network, env


def assert_valid_types(
    network_type: str,
    action_type: str ,
    environment_mode: str
):
    network_types = ["feedforward", "recurrent"]
    action_types = ["continuous", "discrete"]
    environment_modes = ["multiple", "single"]
    assert network_type in network_types, f"Invalid network_type: {network_type}. Must be one of {network_types}"
    assert action_type in action_types, f"Invalid action_type: {action_type}. Must be one of {action_types}"
    assert environment_mode in environment_modes, f"Invalid environment_mode: {environment_mode}. Must be one of {environment_modes}"

# --- Only execute the tests if run directly ---
if __name__ == "__main__":
    test_both_network_types(n_envs = 3, num_steps = 4, network_types=["feedforward", "recurrent"], action_types=["continuous", "discrete"], environment_modes=["multiple", "single"])
