import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
import PolicyNetwork 
import ValueNetwork
import numpy as np
from pathlib import Path
import time
import os


class PPO():
    def __init__(
            self,
            env: gym.Env,
            initial_policy : PolicyNetwork,
            value_function : ValueNetwork,
            optimizer_args: dict,
            mode: str = "deploy"
            ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.env = env
        self.policy : PolicyNetwork = initial_policy.to(self.device)
        self.value_function :ValueNetwork = value_function.to(self.device)
        self.adam_stepsize = optimizer_args.get("adam_stepsize", 3e-4)
        self.mini_batch_size = optimizer_args.get("mini_batch_size", 64) # TODO: implement logic for when actors*horizon < batch_size
        self.optimization_epochs = optimizer_args.get("optimization_epochs", 64) # What do we do with this?
        self.optimizer = optim.Adam(self.policy.parameters(), lr=self.adam_stepsize)
        self.value_optimizer = optim.Adam(self.value_function.parameters(), lr=self.adam_stepsize) # Initially separate into a different optimiser that for now uses the same parameter values as the policy one
        self.mode = mode
        self.set_mode(mode)
        # TODO: unterscheidung zwischen optimizer args für policy opt und value opt
        


    # TODO: think about stopping criterion (probably its better to be able to give one than only regulating via max_iterations) -> from paper: If the mean KL-divergence of the new policy from the old grows beyond a threshold, we stop taking gradient steps.
    
    def train(self, gamma, gae_lambda, horizon, iterations):
        for iteration in range(iterations):
            print(f"Now training iteration {iteration + 1} out of {iterations}...")
            advantage_estimates_of_actor = []
            trajectories = self.run_policy_in_env(horizon)
            advantage_estimates_of_actor = self.advantage_estimates(trajectories, gamma, gae_lambda)
            self.update_policy(trajectories, advantage_estimates_of_actor) #This corresponds to 'optimize surrogate' and 'theta_old := theta'
            self.update_value_network(trajectories, gamma)
             #TODO for later: do we need to be able to give loss as argument?


            #TODO: Can we run actors in parallel?
            #TODO: What about the horizon? It seems pretty critical to make it a very high value
    
    def run_policy_in_env(self, horizon):
        """
        Returns trajectories and log_probs of the actions taken

        Args:
            int: horizon

        Returns:
            trajectories: list of length horizon of (seven-tuple)
            torch.Tensor: tensor of dim ? with log_probs of actions taken
        """
    # num_actors is encoded in the environment already
        obs, _ = self.env.reset()
        trajectories = {
            "obs": [],
            "reward": [],
            "action": [],
            "next_obs": [],
            "terminated": [],
            "truncated": [],
            "info": [],
            "log_prob": []
        }
        for t in range(horizon):
            actions, log_probs = self.policy.sample_probabilistic_action(obs)
            next_obs, reward, terminated, truncated, info = self.env.step(actions)

            trajectories["obs"].append(obs)
            trajectories["action"].append(actions)
            trajectories["reward"].append(reward)
            trajectories["next_obs"].append(next_obs)
            trajectories["terminated"].append(terminated)
            trajectories["truncated"].append(truncated)
            trajectories["info"].append(info)
            trajectories["log_prob"].append(log_probs)

            if np.all(terminated):
                break
            
            obs = next_obs

            rewards = np.stack(trajectories["reward"])
            if rewards.ndim == 1:
                rewards = rewards[:, None]

            total_return = rewards.sum()
            mean_return = rewards.sum(axis=0).mean()

        print(f"Total Rewards: {total_return}")
        print(f"Mean Rewards: {mean_return}")
        return trajectories

    def advantage_estimates(self, trajectories, gamma, gae_lambda):
        # Convert numpy arrays to torch tensors first
        obs        = torch.from_numpy(np.stack(trajectories["obs"])).float().to(self.device)         # [T, N, obs_dim]
        rewards    = torch.tensor(np.array(trajectories["reward"]), dtype=torch.float32).to(self.device)      # [T, N]
        actions    = torch.tensor(np.array(trajectories["action"]), dtype=torch.int64).to(self.device)        # [T, N]
        next_obs   = torch.from_numpy(np.stack(trajectories["next_obs"])).float().to(self.device)   # [T, N, obs_dim]
        terminated = torch.tensor(np.array(trajectories["terminated"]), dtype=torch.bool).to(self.device)     # [T, N]
        truncated  = torch.tensor(np.array(trajectories["truncated"]), dtype=torch.bool).to(self.device)      # [T, N]
        
        V      = self.value_function(obs)       # [T, N, 1] or [T, N]
        V_next = self.value_function(next_obs)  # [T, N, 1] or [T, N]
        
        # no bootstrap after true terminal transitions
        V_next[terminated] = 0.0
        
        delta = rewards + gamma * V_next.squeeze(-1) - V.squeeze(-1)  # [T, N]
        
        T = len(trajectories["reward"])
        
        advantages = torch.zeros_like(delta)  # [T, N]
        
        #gae = 0.0
        gae = torch.zeros(delta.shape[1] if delta.ndim > 1 else 1, device=self.device)
        # TODO: prove/check this recursive formulation of the advantages
        for t in reversed(range(T)):
            mask = 1.0 - terminated[t].float()   # [N]
            gae = delta[t] + gamma * gae_lambda * mask * gae
            advantages[t] = gae
        
        return advantages


    def update_policy(self, trajectories, advantages, clip_epsilon=0.2):
        # Convert lists to tensors / arrays
        obs_arr      = np.stack(trajectories["obs"])        # [T, obs_dim] or [T, N, obs_dim]
        actions_arr  = np.stack(trajectories["action"])    # [T,] or [T, N]
        old_logp_arr = np.stack([lp.detach().cpu().numpy() for lp in trajectories["log_prob"]])  # [T,] or [T, N]
        advantages_arr = np.array([adv.detach().cpu().numpy() for adv in advantages])             # [T,] or [T, N]

        obs     = torch.from_numpy(obs_arr).float().to(self.device)
        actions = torch.from_numpy(actions_arr).float().to(self.device)
        old_log_probs = torch.from_numpy(old_logp_arr).float().to(self.device)
        advantages = torch.from_numpy(advantages_arr).float().to(self.device)

        # Flatten time × env dimension for vectorized environments
        if obs.ndim == 3:  # [T, N, obs_dim]
            T, N, D = obs.shape
            obs         = obs.reshape(T * N, D)
            actions     = actions.reshape(T * N, -1)
            old_log_probs = old_log_probs.reshape(T * N)
            advantages  = advantages.reshape(T * N)
        else:
            T = obs.shape[0]  # single-env

        # slice trajectories into batches over flattened time/env dimension
        indices = torch.randperm(obs.shape[0], device=self.device)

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

                # compute the actions logprobs under current parameters
                new_logp_mb = self.policy.get_log_prob(obs_mb, actions_mb)

                # compute ratio = exp(new - old)
                ratio = torch.exp(new_logp_mb - old_logp_mb)

                # compute unclipped objective
                unclipped_obj = ratio * advantages_mb

                # compute clipped objective
                clipped_obj = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages_mb

                # take minimum of them
                objective_array = torch.min(unclipped_obj, clipped_obj)

                # compute loss ('-' because we maximize)
                policy_loss = -objective_array.mean()

                # compute gradient and call optimizer step
                self.optimizer.zero_grad()
                policy_loss.backward()
                self.optimizer.step()

        print(f"Policy loss: {policy_loss.item()}")

    def update_value_network(self, trajectories, gamma):

        # Define MSE Loss for regression used in Value Function Network
        value_loss_function = nn.MSELoss()
        rewards_arr = np.stack(trajectories["reward"])   # shape (T,) or (T, N)
        obs_arr     = np.stack(trajectories["obs"])      # shape (T, obs_dim) or (T, N, obs_dim)
        if rewards_arr.ndim == 1:
            n_trajectories = 1
        else:
            n_trajectories = rewards_arr.shape[1]


        # Optimization loop
        for epoch in range(self.optimization_epochs):
        
            # Shuffle trajectory order
            traj_indices = torch.randperm(n_trajectories).tolist()

            # Process trajectories in batches
            for start_idx in range(0, n_trajectories, self.mini_batch_size):
                end_idx = min(start_idx + self.mini_batch_size, n_trajectories)
                batch_traj_indices = traj_indices[start_idx:end_idx]

                batch_obs_list = []
                batch_returns_list = []

                # Process each trajectory in the batch
                for idx in batch_traj_indices:
                
                    if rewards_arr.ndim == 1:
                        traj_rewards = torch.tensor(rewards_arr, dtype=torch.float32).view(-1, 1).to(self.device)
                        traj_obs = torch.from_numpy(obs_arr).float().to(self.device)
                    else:
                        traj_rewards = torch.tensor(rewards_arr[:, idx], dtype=torch.float32).view(-1, 1).to(self.device)
                        traj_obs = torch.from_numpy(obs_arr[:, idx]).float().to(self.device)

                    # Calculate discounted rewards (returns) for this trajectory
                    discounted_rewards = torch.zeros_like(traj_rewards)
                    current_discounted_reward = 0.0

                    for t in reversed(range(traj_rewards.shape[0])):
                        current_discounted_reward = traj_rewards[t] + gamma * current_discounted_reward
                        discounted_rewards[t] = current_discounted_reward

                    batch_obs_list.append(traj_obs)
                    batch_returns_list.append(discounted_rewards)

                # Concatenate all trajectories in this batch
                batch_obs = torch.cat(batch_obs_list, dim=0)
                batch_returns = torch.cat(batch_returns_list, dim=0)

                # Predict values for current network parameters
                predicted_values = self.value_function(batch_obs)

                # Calculate loss
                value_loss = value_loss_function(predicted_values, batch_returns.detach())

                # Backpropagation
                self.value_optimizer.zero_grad()
                value_loss.backward()
                self.value_optimizer.step()

        print(f"Value Function Loss: {value_loss.item()}")

    def set_mode(self, mode: str):
        self.policy.mode = mode
        if mode == "train":
            self.policy.train()
            self.value_function.train()
        else:
            self.policy.eval()
            self.value_function.eval()

    def save_minimal_model(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        directory = Path(f"models/{timestamp}")
        directory.mkdir(parents=True, exist_ok=True)

        torch.save(self.policy.state_dict(), f"models/{timestamp}/policy.pth")
        torch.save(self.value_function.state_dict(), f"models/{timestamp}/value_function.pth")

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
            "step": current_step,          # optional
            "other_info": {"gamma": gamma} # optional
        }

        torch.save(checkpoint, f"models/{timestamp}/checkpoints/ppo_checkpoint_{current_epoch + 1}.pth")

    def load_minimal_model(self, model_folder: str):
        policy_model_str = f"models/{model_folder}/policy.pth"
        value_fcn_model_str = f"models/{model_folder}/value_function.pth"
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






        


