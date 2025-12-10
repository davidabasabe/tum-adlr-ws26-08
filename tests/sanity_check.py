import gymnasium as gym
import metaworld

# create ML1 environment objects
train_envs = gym.make("Meta-World/ML-1-train" , env_name = "reach-v3",seed = 42 )

