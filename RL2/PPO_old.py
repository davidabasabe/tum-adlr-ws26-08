import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from .PolicyNetwork import PolicyNetwork 
from .ValueNetwork import ValueNetwork
import numpy as np
from pathlib import Path
import time
import os
import wandb


class PPO():
    def __init__(
            self,
            env: gym.Env,
            optimizer_args=None,
            initial_policy=None,
            value_function=None,
            
            mode: str = "deploy",
            use_wandb: bool = False,
            wandb_config: dict = None,
            save_best: bool = True
            ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = env
        self.use_wandb = use_wandb
        self.highest_mean_reward = -np.inf
        self.timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        self.save_best = save_best
        
        # get obs and action space
        if hasattr(env, "single_observation_space"):
            obs_space =env.single_observation_space
        else:
            obs_space = env.observation_space
        if hasattr(env, "single_action_space"):
            act_space = env.single_action_space
        else:
            act_space = env.action_space

        # initialize the policy 
        if(initial_policy is None):
            num_hidden = 256
            if isinstance(obs_space, gym.spaces.Discrete):
                in_features = obs_space.n
            else:
                in_features = obs_space.shape[0]
            policy_hidden_one = nn.Linear(in_features, num_hidden)
            #policy_activation = nn.Tanh()
            policy_activation = nn.ReLU()
            policy_hidden_two = nn.Linear(num_hidden, num_hidden)
            #policy_activation_two = nn.Tanh()
            policy_activation_two = nn.ReLU()
            hidden_layers = [policy_hidden_one, policy_activation, policy_hidden_two, policy_activation_two]
            initial_policy = PolicyNetwork(obs_space, act_space, nn.Sequential(*hidden_layers))

        self.policy= initial_policy.to(self.device)
            
        # initialize the value function
        if (value_function is None):
            num_hidden = 256
            if isinstance(obs_space, gym.spaces.Discrete):
                in_features = obs_space.n
            else:
                in_features = obs_space.shape[0]
            value_hidden_one = nn.Linear(in_features, num_hidden)
            value_relu = nn.ReLU()
            value_hidden_two = nn.Linear(num_hidden, num_hidden)
            value_relu_two = nn.ReLU()
            hidden_layers = [value_hidden_one, value_relu, value_hidden_two, value_relu_two]
            value_function = ValueNetwork(obs_space, nn.Sequential(*hidden_layers))
        self.value_function = value_function.to(self.device)

        # default values
        default_adam_stepsize = 1e-3
        default_mini_batch_size = 64
        default_epochs = 10

        # optimizer_args can be None or a dictionary
        optimizer_args = None  # or {"adam_stepsize": 5e-4, "epochs": 20}

        # safe extraction with defaults
        self.adam_stepsize = optimizer_args.get("adam_stepsize", default_adam_stepsize) \
            if optimizer_args is not None else default_adam_stepsize

        self.mini_batch_size = optimizer_args.get("mini_batch_size", default_mini_batch_size) \
            if optimizer_args is not None else default_mini_batch_size

        self.optimization_epochs = optimizer_args.get("epochs", default_epochs) \
            if optimizer_args is not None else default_epochs
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.adam_stepsize, )
        self.value_optimizer = optim.Adam(self.value_function.parameters(), lr=self.adam_stepsize)

        # Initialize W&B if enabled
        if self.use_wandb and wandb_config is not None:
            wandb.init(**wandb_config)
            # Log hyperparameters
            wandb.config.update({
                "device": str(self.device),
                "optimizer_args": optimizer_args
            })
        
        self.mode = mode
        self.set_mode(mode)
        # TODO: unterscheidung zwischen optimizer args für policy opt und value opt
        
        # W&B: Watch models (ONLY W&B ADDITION HERE)
        if self.use_wandb:
            wandb.watch(self.policy, log='all', log_freq=100)
            wandb.watch(self.value_function, log='all', log_freq=100)


    # TODO: think about stopping criterion (probably its better to be able to give one than only regulating via max_iterations) -> from paper: If the mean KL-divergence of the new policy from the old grows beyond a threshold, we stop taking gradient steps.
    
    def train(self, gamma, gae_lambda, horizon, iterations, target_kl=0.015):
        for iteration in range(iterations):
            print(f"Now training iteration {iteration + 1} out of {iterations}...")
            trajectories = self.run_policy_in_env(horizon, iteration) 
            
            obs_arr = np.stack(trajectories["obs"])
            next_obs_arr = np.stack(trajectories["next_obs"])
            
            with torch.no_grad():
                obs_tensor = torch.from_numpy(obs_arr).float().to(self.device)
                next_obs_tensor = torch.from_numpy(next_obs_arr).float().to(self.device)
                
                values = self.value_function(obs_tensor).cpu().numpy()
                next_values = self.value_function(next_obs_tensor).cpu().numpy()
            
            advantage_estimates_of_actor = self.advantage_estimates(trajectories, gamma, gae_lambda, values, next_values)

            # Calculate value targets using GAE (advantages + values)
            values_tensor = torch.from_numpy(values).squeeze(-1).to(self.device)
            value_targets = advantage_estimates_of_actor + values_tensor

            self.update_policy(trajectories, advantage_estimates_of_actor, iteration=iteration, target_kl=target_kl)  
            self.update_value_network(trajectories, value_targets, iteration=iteration)

            #TODO: Can we run actors in parallel?
            #TODO: What about the horizon? It seems pretty critical to make it a very high value
    
    def run_policy_in_env(self, horizon, h_in=None, iteration=None, env=None):
        """
        Returns trajectories and log_probs of the actions taken

        Args:
            int: horizon
            gymnasium.env: env: RL^2 requires PPO to run in different envs, thats why env is given as an argument. 
            If env=None PPO will use self.env
            h_in: initial hidden_state that is only needed for the forwrad pass in sample_action if the policy is recurrent

        Returns:
            trajectories: list of length horizon of (seven-tuple)
            torch.Tensor: tensor of dim ? with log_probs of actions taken
            hidden_state: only if policy is recurrent. The final hidden_satet is reutrned because RL^2 needs it for next episode
        """
        # define env to use
        if (env is None):
            used_env = self.env
        else:
            used_env = env

        if (self.policy.is_recurrent and h_in is None):
            raise ValueError("The policy is recurrent but you tried to sample an action without giving a hidden_state as arg -> not possible")
        elif (self.policy.is_recurrent):
            hidden_state = h_in 
        # num_actors is encoded in the environment already
        obs, _ = used_env.reset()
    
        # Detect if single env or vectorized env
        is_vectorized = isinstance(used_env.unwrapped, gym.vector.VectorEnv) if hasattr(used_env, 'unwrapped') else False
        if not is_vectorized:
            # Wrap single obs in a list to make it consistent with vectorized format
            obs = [obs]

        trajectories = {
            "obs": [],
            "reward": [],
            "action": [],
            "next_obs": [],
            "terminated": [],
            "truncated": [],
            "info": [],
            "log_prob": [],
            "entropies": []
        }

        if (self.policy.is_recurrent):
            actions = np.zeros(self.policy.action_dimension, dtype=np.float32)
            reward = 0.0 #TODO: check type
            terminated = 0.0 #TODO: check type

        for t in range(horizon):
            if (self.policy.is_recurrent):
                # For RL^2 the Input to the policy is the current state + prev reward and action, see: FastRLviaSlowRL page 2 last sentence onwards
                recurrent_input = np.concatenate([
                    np.array(obs, dtype=np.float32).flatten(),  # current state
                    actions.flatten(),                      # previous action
                    np.array([reward], dtype=np.float32), # previous reward
                    np.array([terminated], dtype=np.float32)    # previous done flag
                ])
                actions, log_probs, entropies, hidden_state = self.policy.sample_probabilistic_action(recurrent_input, hidden_state)
            else:
                actions, log_probs, entropies = self.policy.sample_probabilistic_action(obs)

        #for t in range(horizon):
        #    if self.policy.is_recurrent and h_current is not None:
        #        actions, log_probs, entropies, h_next = self.policy.sample_probabilistic_action(
        #            obs, hidden_state=h_current
        #        )
        #        h_current = h_next
        #    else:
        #        result = self.policy.sample_probabilistic_action(obs)
        #        if self.policy.is_recurrent:
        #            actions, log_probs, entropies, h_next = result
        #            h_current = h_next
        #        else:
        #            actions, log_probs, entropies = result
                
            # For single env, extract the single action
            if not is_vectorized:
                actions = actions[0]

            next_obs, reward, terminated, truncated, info = used_env.step(actions)

            # Wrap single env outputs back into lists for consistency
            if not is_vectorized:
                next_obs = [next_obs]
                reward = [reward]
                terminated = [terminated]
                truncated = [truncated]
                info = [info]

            trajectories["obs"].append(obs if is_vectorized else obs[0])
            trajectories["action"].append(actions)
            trajectories["reward"].append(reward if is_vectorized else reward[0])
            trajectories["next_obs"].append(next_obs if is_vectorized else next_obs[0])
            trajectories["terminated"].append(terminated if is_vectorized else terminated[0])
            trajectories["truncated"].append(truncated if is_vectorized else truncated[0])
            trajectories["info"].append(info)
            trajectories["log_prob"].append(log_probs)
            trajectories["entropies"].append(entropies)

            if (is_vectorized and np.all(terminated)) or (not is_vectorized and terminated[0]):
                break
            
            obs = next_obs

        rewards = np.stack(trajectories["reward"])
        if rewards.ndim == 1:
            rewards = rewards[:, None]

        # Calculate per-environment episode returns
        episode_returns = rewards.sum(axis=0)  # Shape: (n_envs,)

        mean_return = episode_returns.mean()
        max_return = episode_returns.max()
        min_return = episode_returns.min()
        std_return = episode_returns.std()

        print(f"Mean Episode Return: {mean_return:.2f} (±{std_return:.2f})")
        print(f"Return Range: [{min_return:.2f}, {max_return:.2f}]")

        if self.save_best and mean_return > self.highest_mean_reward:
            self.highest_mean_reward = mean_return
            self.save_minimal_model('best_performance')
            print(f"Saving new best model with mean rewards: {mean_return}")
        
        # W&B LOGGING
        if self.use_wandb and iteration is not None:
            wandb.log({
                "rollout/mean_return": float(mean_return),
            "rollout/max_return": float(max_return),
            "rollout/min_return": float(min_return),
            "rollout/std_return": float(std_return),
            "rollout/horizon_steps": len(trajectories["reward"]),
            "iteration": iteration
            })
        
        if (self.policy.is_recurrent):
            return trajectories, hidden_state
        return trajectories

    def advantage_estimates(self, trajectories, gamma, gae_lambda, values, next_values):
        rewards = torch.tensor(np.array(trajectories["reward"]), dtype=torch.float32).to(self.device)
        terminated = torch.tensor(np.array(trajectories["terminated"]), dtype=torch.bool).to(self.device)
        
        V = torch.from_numpy(values).float().to(self.device).squeeze(-1)
        V_next = torch.from_numpy(next_values).float().to(self.device).squeeze(-1)
        
        V_next[terminated] = 0.0
        
        delta = rewards + gamma * V_next - V
        
        T = len(trajectories["reward"])
        
        advantages = torch.zeros_like(delta)
        
        gae = torch.zeros(delta.shape[1] if delta.ndim > 1 else 1, device=self.device)
        # TODO: prove/check this recursive formulation of the advantages
        for t in reversed(range(T)):
            mask = 1.0 - terminated[t].float()
            gae = delta[t] + gamma * gae_lambda * mask * gae
            advantages[t] = gae
        
        return advantages


    def update_policy(self, trajectories, advantages, clip_epsilon=0.2, entropy_coeff=0.01, iteration=None, target_kl=0.015):
        # Convert lists to tensors / arrays
        obs_arr      = np.stack(trajectories["obs"])
        actions_arr  = np.stack(trajectories["action"])
        old_logp_arr = np.stack([lp.detach().cpu().numpy() for lp in trajectories["log_prob"]])
        advantages_arr = np.array([adv.detach().cpu().numpy() for adv in advantages])
        entropies_arr = np.stack([ent.detach().cpu().numpy() for ent in trajectories["entropies"]])

        obs     = torch.from_numpy(obs_arr).float().to(self.device)

        if self.policy.action_type == "discrete":
            actions = torch.from_numpy(actions_arr).long().to(self.device)
        else:
            actions = torch.from_numpy(actions_arr).float().to(self.device)

        old_log_probs = torch.from_numpy(old_logp_arr).float().to(self.device)
        advantages = torch.from_numpy(advantages_arr).float().to(self.device)
        entropies = torch.from_numpy(entropies_arr).float().to(self.device)

        # Flatten time × env dimension for vectorized environments
        if obs.ndim == 3:
            T, N, D = obs.shape
            obs         = obs.reshape(T * N, D)

            if self.policy.action_type == "discrete":
                actions = actions.reshape(T * N)
            else:
                actions = actions.reshape(T * N, -1)

            old_log_probs = old_log_probs.reshape(T * N)
            advantages  = advantages.reshape(T * N)

            if self.policy.action_type == "continuous":
                entropies = entropies.reshape(T * N, -1)
            else:
                entropies = entropies.reshape(T * N)
        else:
            T = obs.shape[0]

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # slice trajectories into batches over flattened time/env dimension
        indices = torch.randperm(obs.shape[0], device=self.device)

        # W&B TRACKING
        all_policy_losses = []
        all_ratios = []
        all_clip_fractions = []
        all_entropies = []
        all_kl_divs = []

        # Early stopping flag
        early_stopped = False

        # optimization loops
        for epoch in range(self.optimization_epochs):
            # iteration over batches
            for start in range(0, obs.shape[0], self.mini_batch_size):
                end = start + self.mini_batch_size
                mb_idx = indices[start:end]

                # create the batch parts
                obs_mb        = obs[mb_idx]
                actions_mb    = actions[mb_idx]
                old_logp_mb   = old_log_probs[mb_idx]
                advantages_mb = advantages[mb_idx]
                entropies_mb = entropies[mb_idx]

                # compute the actions logprobs under current parameters
                if self.policy.is_recurrent:
                    # Reset hidden state for batch processing
                    h_in = self.policy.get_reset_hidden_state(batch_size=obs_mb.shape[0])
                    new_logp_mb = self.policy.get_log_prob(obs_mb, actions_mb, hidden_state=h_in)
                else:
                    new_logp_mb = self.policy.get_log_prob(obs_mb, actions_mb)

                # compute ratio = exp(new - old)
                ratio = torch.exp(new_logp_mb - old_logp_mb)

                # compute unclipped objective
                unclipped_obj = ratio * advantages_mb

                # compute clipped objective
                clipped_obj = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_mb

                # take minimum of them
                objective_array = torch.min(unclipped_obj, clipped_obj)

                # compute entropy
                if self.policy.action_type == "continuous":
                    entropies_mb = entropies_mb.sum(dim=-1)
                entropy_loss = entropies_mb.mean()

                # compute loss ('-' because we maximize)
                policy_loss = -objective_array.mean() - (entropy_coeff * entropy_loss)

                # compute gradient and call optimizer step
                self.optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

                # Track metrics
                all_policy_losses.append(policy_loss.item())
                all_ratios.append(ratio.mean().item())
                all_entropies.append(entropy_loss.item())
                clip_fraction = ((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).float().mean().item()
                all_clip_fractions.append(clip_fraction)
                kl_div = (old_logp_mb - new_logp_mb).mean().item()
                all_kl_divs.append(kl_div)

                # Early stopping based on KL divergence
                #if kl_div > target_kl:
                #    print(f"Early stopping at epoch {epoch+1} due to KL={kl_div:.4f} > {target_kl}")
                #    early_stopped = True
                #    break
                
            #if early_stopped:
            #    break

        print(f"Policy loss: {np.mean(all_policy_losses):.4f}, KL: {np.mean(all_kl_divs):.6f}")

        # W&B LOGGING
        if self.use_wandb and iteration is not None:
            wandb.log({
                "train/policy_loss": np.mean(all_policy_losses),
                "train/policy_ratio": np.mean(all_ratios),
                "train/clip_fraction": np.mean(all_clip_fractions),
                "train/entropy": np.mean(all_entropies),
                "train/approx_kl": np.mean(all_kl_divs),
                "train/early_stopped": early_stopped,
                "iteration": iteration
            })

    def update_value_network(self, trajectories, value_targets, iteration=None):
        """
        Updated to use GAE-based value targets instead of raw returns
        """
        value_loss_function = nn.MSELoss()
        obs_arr = np.stack(trajectories["obs"])

        # Handle single vs vectorized envs
        if obs_arr.ndim == 2:
            obs_arr = obs_arr[:, np.newaxis, :]

        T, N, D = obs_arr.shape

        # Convert value_targets to numpy if it's a tensor
        if torch.is_tensor(value_targets):
            value_targets_arr = value_targets.detach().cpu().numpy()
        else:
            value_targets_arr = value_targets

        # Reshape value targets to match obs shape
        if value_targets_arr.ndim == 1:
            value_targets_arr = value_targets_arr.reshape(T, N)

        # Flatten time×env dimension for proper batching
        obs_flat = obs_arr.reshape(T * N, D)
        targets_flat = value_targets_arr.reshape(T * N)

        obs_tensor = torch.from_numpy(obs_flat).float().to(self.device)
        targets_tensor = torch.from_numpy(targets_flat).float().to(self.device)

        # Optimization loop
        epoch_losses = []
        for epoch in range(self.optimization_epochs):
            # Shuffle indices for each epoch
            indices = torch.randperm(T * N, device=self.device)
            batch_losses = []

            for start in range(0, T * N, self.mini_batch_size):
                end = min(start + self.mini_batch_size, T * N)
                mb_idx = indices[start:end]

                # Get mini-batch
                batch_obs = obs_tensor[mb_idx]
                batch_targets = targets_tensor[mb_idx]

                # Forward pass
                if self.value_function.is_recurrent:
                    h_in = self.value_function.get_reset_hidden_state(batch_size=batch_obs.shape[0])
                    predicted_values, _ = self.value_function.forward(batch_obs, h_in=h_in)
                else:
                    predicted_values = self.value_function(batch_obs)
                value_loss = value_loss_function(predicted_values, batch_targets)

                # Backward pass
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value_function.parameters(), max_norm=0.5)
                self.value_optimizer.step()

                batch_losses.append(value_loss.item())

            epoch_losses.append(np.mean(batch_losses))

        print(f"Value Function Loss: {np.mean(epoch_losses):.4f}")

        # W&B LOGGING
        if self.use_wandb and iteration is not None:
            wandb.log({
                "train/value_loss": np.mean(epoch_losses),
                "iteration": iteration
            })

    def set_mode(self, mode: str):
        self.policy.mode = mode
        if mode == "train":
            self.policy.train()
            self.value_function.train()
        else:
            self.policy.eval()
            self.value_function.eval()

    def save_minimal_model(self, model_name: str = ''):
        timestamp = self.timestamp
        directory = Path(f"models/{timestamp}")
        directory.mkdir(parents=True, exist_ok=True)

        policy_name = 'policy.pth'
        value_net_name = 'value_function.pth'

        if model_name:
            policy_name = model_name + '_policy.pth'
            value_net_name = model_name + '_value_function.pth'

        torch.save(self.policy.state_dict(), f"models/{timestamp}/{policy_name}")
        torch.save(self.value_function.state_dict(), f"models/{timestamp}/{value_net_name}")
        
        # W&B: Save model as artifact
        if self.use_wandb:
            artifact = wandb.Artifact(f'model-{timestamp}', type='model')
            artifact.add_file(f"models/{timestamp}/{policy_name}")
            artifact.add_file(f"models/{timestamp}/{value_net_name}")
            wandb.log_artifact(artifact)

    def save_model_checkpoint(self, current_epoch: int, current_step: int, gamma: float = 0.99):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        directory = Path(f"models/{timestamp}/checkpoints")
        directory.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "policy_state_dict": self.policy.state_dict(),
            "value_state_dict": self.value_function.state_dict(),
            "policy_optimizer": self.optimizer.state_dict(),
            "value_optimizer": self.value_optimizer.state_dict(),
            "epoch": current_epoch,
            "step": current_step,
            "other_info": {"gamma": gamma}
        }

        torch.save(checkpoint, f"models/{timestamp}/checkpoints/ppo_checkpoint_{current_epoch + 1}.pth")

    def load_minimal_model(self, model_folder: str, model_name: str = 'final_step'):
        policy_name = model_name + '_policy.pth'
        value_net_name = model_name + '_value_function.pth'

        policy_model_str = f"models/{model_folder}/{policy_name}"
        value_fcn_model_str = f"models/{model_folder}/{value_net_name}"
        self.policy.load_state_dict(torch.load(policy_model_str))
        self.value_function.load_state_dict(torch.load(value_fcn_model_str))

    def load_model_checkpoint(self, model_folder: str, epoch: int):
        checkpoint_directory_str = f"models/{model_folder}/checkpoints/ppo_checkpoint_{str(epoch)}"
        checkpoint = torch.load(checkpoint_directory_str)

        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.value_function.load_state_dict(checkpoint["value_state_dict"])

        self.optimizer.load_state_dict(checkpoint["policy_optimizer"])
        self.value_optimizer.load_state_dict(checkpoint["value_optimizer"])

        epoch = checkpoint["epoch"]
        step = checkpoint["step"]

        return epoch, step
    
    def finish_wandb(self):
        if self.use_wandb:
            wandb.finish()