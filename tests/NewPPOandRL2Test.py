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
from RL2.RL2 import RL2_training_loop
from RL2.utils import determine_action_number
import metaworld
import gymnasium as gym
from RL2.TaskFactory import TaskFactory, TaskSpec
num_envs = 2
horizon=3
num_epochs = 3
gamma = 0.9
trials = 3
gae_lambda = 0.9
policy_optimizer_args = {}
value_optimizer_args = {}
episodes_per_trial = 4
clip_epsilon = 1.0
mini_batch_size = 10
entropy_coeff = 0.01
gradient_max_norm = 0.2
iterations = 2

def test_PPO_functions(network_types=["recurrent","feedforward" ], action_types=["continuous", "discrete"], environment_modes=["multiple","single" ]):
    print("TEST FOR PPO HELPER FUNCTIONS:")
    print(F"num_envs = {num_envs}")
    print(F"horizon = {horizon}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"
)
    
    for action_type in action_types:
        for network_type in network_types:
            for environment_mode in environment_modes:
                print(f"\033[31m{action_type} + {network_type} + {environment_mode}:\033[0m")
                policy, value_network, env = create_test_env_and_networks(n_envs=num_envs, network_type=network_type, action_type=action_type, environment_mode=environment_mode, should_print=False, device=device)
                derived_action_type = determine_action_type(env)
                assert derived_action_type == action_type, f"derived action_type = {derived_action_type} but in reality is {action_type}"
                action_num = determine_action_number(env)
                print(F"algo thinks that this many actions are there: {action_num}")
                obs, info = env.reset()
                trajectories, observation_metrics = run_policy_in_env(policy=policy, env=env, start_obs=obs, horizon=horizon, network_input_creator=PPO_network_input_creator)
                print(F"| run_policy_in_env -> worked\033[92m✔\033[0m")
                
                
                obs, actions, rewards, next_obs, terminateds, truncateds, infos, old_log_probs, network_inputs = extract_and_make_tensor(trajectories, device, action_type)
                
                # print(F"| obs.shape: {obs.shape}")
                # print(F"| next_obs.shape: {next_obs.shape}")
                print(F"| actions.shape: {actions.shape}")
                # print(F"| terminateds.shape: {terminateds.shape}")
                # print(F"| truncateds.shape: {truncateds.shape}")
                # print(F"| old_log_probs.shape: {old_log_probs.shape}")
                advantages, returns = compute_advantages_and_returns(value_network, rewards, terminateds, truncateds, gamma, gae_lambda, network_inputs, device)
                print(F"| compute_advantages_and_returns -> worked\033[92m✔\033[0m")
                print(F"| returns.shape: {returns.shape}")
                print(F"| advantages.shape: {advantages.shape}")
                
                policy_optimizer, value_optimizer = build_optimizers(policy, value_network, policy_optimizer_args, value_optimizer_args)
                print("| Build_optimizers worked")
                networks_are_recurrent = True if (network_type== "recurrent") else False
                performance_metrics = PPO_update_networks(policy, value_network, policy_optimizer, value_optimizer, num_epochs, network_inputs, actions, old_log_probs, advantages, returns, networks_are_recurrent,
                    action_type, clip_epsilon, mini_batch_size, entropy_coeff, gradient_max_norm
                    )
                print("| PPO_update_networks -> worked\033[92m✔\033[0m")
                print(f"\033[31m{action_type} + {network_type} + {environment_mode} -> worked\033[0m\n")
    print("\033[92m✔✔✔ --- HELPER FUNCTIONS TEST WORKED --- ✔✔✔\033[0m")
    
def test_PPO_training_loop(network_types=["feedforward", "recurrent"], action_types=["discrete", "continuous"], environment_modes=["multiple", "single" 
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
                
                policy, value_network, env = create_test_env_and_networks(n_envs=num_envs, network_type=network_type, action_type=action_type, environment_mode=environment_mode, should_print=False, device=device)
                
                networks_are_recurrent = True if (network_type== "recurrent") else False
                print(F"does algo think the networks are recurrent: {networks_are_recurrent}")
                PPO_training_loop(env, policy, value_network, networks_are_recurrent, horizon, clip_epsilon, num_epochs, 
                                  mini_batch_size=mini_batch_size,
                                  entropy_coeff=entropy_coeff,
                                  gradient_max_norm=gradient_max_norm,
                                  gamma=gamma,
                                  gae_lambda=gae_lambda, 
                                  network_input_creator=PPO_network_input_creator,
                                  use_wandb=False,
                                  iterations=iterations
                                  )
                print(f"\033[31m{action_type} + {network_type} + {environment_mode} -> worked\033[0m\n")
    print("\033[92m✔✔✔ --- PPO Training Loop Test Worked --- ✔✔✔\033[0m")

def test_RL2_training_loop(
        network_types=["recurrent"], #RL2 doesnt work with feedforward
        action_types=["discrete","continuous"], 
        environment_modes=["multiple", "single"]
        ):
    print("TEST FOR RL2 TRAINING LOOP:")
    print(F"num_envs = {num_envs}")
    print(F"horizon = {horizon}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"
)
    for action_type in action_types:
        for network_type in network_types:
            for environment_mode in environment_modes:
                print(f"\033[31m{action_type} + {network_type} + {environment_mode}:\033[0m")
                policy, value_network, env = create_test_env_and_networks(n_envs=num_envs, network_type=network_type, 
                                                                          action_type=action_type, environment_mode=environment_mode, 
                                                                          should_print=False, forRL2=True, device=device)
                networks_are_recurrent = True if (network_type== "recurrent") else False
                used_num_envs = 1 if (environment_mode=="single") else num_envs
                MDP_sampler = generate_Task_sampler(action_type, num_envs) 
                print("| Generating sampler worked")
                env = MDP_sampler.sample()
                print(f"| act_number = {determine_action_number(env)}")
                print("| sampling a task worked")
                RL2_training_loop(
                    policy, 
                    value_network,
                    MDP_sampler,
                    trials=trials,
                    episodes_per_trial=episodes_per_trial,
                    horizon=horizon,
                    gamma=gamma,
                    gae_lambda=gae_lambda,
                    num_epochs=num_epochs,clip_epsilon=clip_epsilon,
                    mini_batch_size=mini_batch_size, entropy_coeff=entropy_coeff, gradient_max_norm=gradient_max_norm,)
                print(f"\033[31m{action_type} + {network_type} + {environment_mode} -> worked\033[0m\n")
    print("\033[92m✔✔✔ --- RL2 Training Loop Test Worked --- ✔✔✔\033[0m")


def PPO_network_input_creator(next_obs, prev_action, prev_reward, prev_done, action_type, num_actions, device=None):
    return next_obs

def generate_Task_sampler(action_type: str, num_envs):
    """
    Generate a TaskFactory for RL² experiments.
    
    - Discrete: LunarLander-v3
    - Continuous: MetaWorld ML1 pick-place-v3 / PickAndReach
    - Each TaskFactory contains 5 copies of the same task with uniform weights
    """
    
    task_specs = []

    if action_type == "discrete":
        # Sample one LunarLander environment
        base_env_ctor = lambda: gym.make("LunarLander-v3")
        for _ in range(5):
            task_specs.append(
                TaskSpec(env_ctor=base_env_ctor, kwargs={}, weight=1.0)
            )

    elif action_type == "continuous":
        # Prepare MetaWorld ML1 PickAndReach task
        ml1 = metaworld.ML1('pick-place-v3')
        # Sample one train task
        task = ml1.train_tasks[0]
        base_env_ctor = ml1.train_classes['pick-place-v3']
        for _ in range(5):
            task_specs.append(
                TaskSpec(env_ctor=base_env_ctor, kwargs={"render_mode": None}, task=task, weight=1.0)
            )
    else:
        raise ValueError(f"Unsupported action_type: {action_type}")

    return TaskFactory(task_specs, num_envs)



<<<<<<< HEAD
test_PPO_functions()
test_PPO_training_loop()
#test_RL2_training_loop()
=======
#test_PPO_functions()
#test_PPO_training_loop()
test_RL2_training_loop()
>>>>>>> 192b3bf (RL2 training loop test now passes (only for syntax))

