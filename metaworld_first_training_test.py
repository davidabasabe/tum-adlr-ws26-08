import wandb
from wandb.integration.sb3 import WandbCallback
from stable_baselines3 import PPO
import metaworld

# Initialise W&B with the model parameters to be used
wandb.init(
    project="metaworld-demo",
    config={
        "env_id": "reach-v3",
        "algo": "PPO",
        "total_timesteps": 200_000,
        "policy": "MlpPolicy",
        "learning_rate": 3e-4,
    },
    sync_tensorboard=True,   # <--- This is key
    monitor_gym=True,        # optional: log video
    save_code=True,
)

# Create a Meta-World Benchmarking Environment using only one task with different goal positions (ML1)
ml1 = metaworld.ML1('reach-v3')
env = ml1.train_classes['reach-v3'](render_mode="human")
task = ml1.train_tasks[0]
env.set_task(task)

# Creating a PPO model as a test for training integrating W&B
model = PPO(
    policy=wandb.config.policy,
    env=env,
    verbose=1,
    learning_rate=wandb.config.learning_rate,
    tensorboard_log=f"runs/{wandb.run.name}",  # <--- Enables TB logging
)

# Train and log using W&B
model.learn(
    total_timesteps=wandb.config.total_timesteps,
    callback=WandbCallback(
        gradient_save_freq=100,
        model_save_path=f"models/{wandb.run.name}",
        verbose=2,
    ),
)

wandb.finish()
