import os
import sys
import torch
# Add parent folder (project/) to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from RL2.PPO import run_policy_in_env
from RL2.PPO import compute_advantages_and_returns
from tests.NewNetworkFilesTest import create_test_env_and_networks
from RL2.PPO import extract_and_make_tensor
from RL2.PPO import PPO_update_networks
from RL2.PPO import build_optimizers
from RL2.PPO import determine_action_type
from RL2.PPO import PPO_training_loop
num_envs = 3
horizon=6
num_epochs = 5
gamma = 0.9
gae_lambda = 0.9
policy_optimizer_args = {}
value_optimizer_args = {}

clip_epsilon = 1.0
mini_batch_size = 100
entropy_coeff = 0.01
gradient_max_norm = 0.2
def test_PPO_functions(network_types=["feedforward", "recurrent"], action_types=["continuous", "discrete"], environment_modes=["multiple", "single" ]):
    print("TEST FOR PPO HELPER FUNCTIONS:")
    print(F"num_envs = {num_envs}")
    print(F"horizon = {horizon}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"
)
    
    for action_type in action_types:
        for network_type in network_types:
            for environment_mode in environment_modes:
                print(f"\033[31m{action_type} + {network_type} + {environment_mode}:\033[0m")
                policy, value_network, env = create_test_env_and_networks(n_envs=num_envs, network_type=network_type, action_type=action_type, environment_mode=environment_mode, should_print=False)
                derived_action_type = determine_action_type(env)
                assert derived_action_type == action_type, f"derived action_type = {derived_action_type} but in reality is {action_type}"
                obs, info = env.reset()
                trajectories = run_policy_in_env(policy=policy, env=env, start_obs=obs, horizon=horizon, network_input_creator=PPO_network_input_creator)
                print(F"| run_policy_in_env -> worked\033[92m✔\033[0m")
                obs, actions, rewards, next_obs, terminateds, truncateds, infos, old_log_probs, entropies = extract_and_make_tensor(trajectories, device)
                advantages, returns = compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, obs, next_obs, gamma=gamma, gae_lambda=gae_lambda, device=device)
                print(F"| returns.shape: {returns.shape}")
                print(F"| advantages.shape: {advantages.shape}")
                print(F"| compute_advantages_and_returns -> worked\033[92m✔\033[0m")
                policy_optimizer, value_optimizer = build_optimizers(policy, value_network, policy_optimizer_args, value_optimizer_args)
                print("| Build_optimizers worked")
                networks_are_recurrent = True if (network_type== "recurrent") else False
                PPO_update_networks(policy, value_network, policy_optimizer, value_optimizer, num_epochs, obs, actions, old_log_probs, advantages, returns, networks_are_recurrent,
                    action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm
                    )
                print("| PPO_update_networks -> worked\033[92m✔\033[0m")
                print(f"\033[31m{action_type} + {network_type} + {environment_mode} -> worked\033[0m\n")
    print("\033[92m✔✔✔ --- FULL TEST WORKED --- ✔✔✔\033[0m")
    
def test_PPO_training_loop(network_types=["feedforward", "recurrent"
                                          ], action_types=["continuous", "discrete"], environment_modes=["multiple", "single" 
                                                                                                         ]):
    print("TEST FOR PPO TRAINING LOOP:")
    print(F"num_envs = {num_envs}")
    print(F"horizon = {horizon}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"
)
    for action_type in action_types:
        for network_type in network_types:
            for environment_mode in environment_modes:
                print(f"\033[31m{action_type} + {network_type} + {environment_mode}:\033[0m")
                policy, value_network, env = create_test_env_and_networks(n_envs=num_envs, network_type=network_type, action_type=action_type, environment_mode=environment_mode, should_print=False)
                networks_are_recurrent = True if (network_type== "recurrent") else False
                PPO_training_loop(env, policy, value_network, networks_are_recurrent, horizon, clip_epsilon, num_epochs, 
                                  mini_batch_size=mini_batch_size,
                                  entropy_coeff=entropy_coeff,
                                  gradient_max_norm=gradient_max_norm,
                                  gamma=gamma,
                                  gae_lambda=gae_lambda,

                                  )
                print(f"\033[31m{action_type} + {network_type} + {environment_mode} -> worked\033[0m\n")
    print("\033[92m✔✔✔ --- PPO Training Loop Test Worked --- ✔✔✔\033[0m")


def PPO_network_input_creator(trajectories, obs):
    return obs   

#test_PPO_functions()
test_PPO_training_loop()