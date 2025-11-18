import mujoco
import gymnasium as gym
import metaworld

# --- Setup ML1 benchmark ---
ml1 = metaworld.ML1('pick-place-v3')

# Create environment with render_mode='human' directly
env = ml1.train_classes['pick-place-v3'](render_mode='human')

# Pick a task and set it
task = ml1.train_tasks[0]
env.set_task(task)
# Wrap with TimeLimit AFTER creating the env
env = gym.wrappers.TimeLimit(env, max_episode_steps=20)
print(env.action_space)
print(env.observation_space)
print(env.observation_space.shape[0])
print("max steps:")
print(env._max_episode_steps) 
# --- Run simulation ---
obs, info = env.reset()
for i in range(10):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    env.render()  # Pop-up window shows simulation
    if done:
        obs, info = env.reset()

env.close()
