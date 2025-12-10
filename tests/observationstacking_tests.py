import gymnasium as gym
import metaworld
from gymnasium.wrappers import FrameStackObservation
from RL2.PPO_Implementation import PPO
from ValueNetwork import ValueNetwork
from PolicyNetwork import PolicyNetwork


# create stacked env
Num_stack = 4
env_dummy = gym.make("Meta-World/MT1" , env_name = 'pick-place-v3', seed=42)
env_stacked = FrameStackObservation(env_dummy, Num_stack)
obs, info = env_stacked.reset()
print("obs shape of stacked_env:", obs.shape)

# create non_stacked env
env = gym.make("Meta-World/MT1" , env_name = 'pick-place-v3', seed=42)
obs, info = env.reset()
print("obs shape of nonstacked_env:", obs.shape)

# create agent for normal
optim_args = {}
unstacked_agent = PPO(env)