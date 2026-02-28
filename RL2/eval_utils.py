"""
RL2/eval_utils.py

Reusable evaluation functions for policy networks.

- evaluate_rendered           : single fixed env, human rendering (qualitative)
- evaluate_rendered_multitask : iterates over a task list, one rendered env per
                                task — useful for MT/multi-goal visualisation
- evaluate_batched            : multi-trial RL² evaluation, no rendering (quantitative)

All functions accept a `network_input_creator` callable with the same signature
used in training, so plain-obs, RL², or any other augmentation scheme works
without any flags or special-casing here.

network_input_creator signature (same as training):
    network_input_creator(obs, prev_actions, rewards, dones,
                          action_type, num_actions, device=device)
                          -> Tensor  (the network's forward input)

Returns
-------
All functions return a results dict. W&B logging is intentionally not done here —
handle it in the calling script so this file stays dependency-free. The returned
dicts contain everything needed to replicate the W&B logging pattern used in the
original training scripts.
"""

import random
import numpy as np
import torch
from typing import Callable
import gymnasium as gym

from RL2.utils import determine_action_number, determine_action_type


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _init_prev_tensors(env: gym.Env, batch_size: int, device: torch.device):
    """
    Build zero prev_actions / prev_rewards and ones prev_dones matching the
    env's action space — mirrors the initialisation in run_policy_in_env so
    network_input_creator sees identical inputs at episode start.
    """
    num_actions = determine_action_number(env)

    if isinstance(env.action_space, gym.spaces.Discrete):
        prev_actions = torch.zeros(batch_size, env.action_space.n)
    else:
        prev_actions = torch.zeros(batch_size, num_actions)

    prev_rewards = torch.zeros(batch_size, 1)
    prev_dones   = torch.ones(batch_size, 1)   # 1 = episode-start signal

    return prev_actions, prev_rewards, prev_dones


def _update_prev_tensors(actions, rewards, done, action_type, num_actions,
                         n_envs, device):
    """Convert step outputs to tensors for the next network_input_creator call,
    matching the format used in the original training/eval scripts."""
    if action_type == "continuous":
        prev_actions = torch.from_numpy(actions).float().to(device)
        if prev_actions.dim() == 1:
            prev_actions = prev_actions.unsqueeze(0)  # [1, act_dim]
    else:
        prev_actions = torch.zeros(n_envs, num_actions, device=device)
        if n_envs == 1:
            prev_actions[0, int(actions)] = 1.0
        else:
            for i, a in enumerate(actions):
                prev_actions[i, int(a)] = 1.0

    rewards_arr = np.array([rewards]) if np.isscalar(rewards) else np.array(rewards)
    done_arr    = np.array([done])    if np.isscalar(done)    else np.array(done)

    prev_rewards = torch.from_numpy(rewards_arr).float().unsqueeze(1).to(device)  # [N, 1]
    prev_dones   = torch.from_numpy(done_arr.astype(np.float32)).unsqueeze(1).to(device)

    return prev_actions, prev_rewards, prev_dones


def _print_summary(mode: str, results: dict, trials: int):
    print(f"\n{'='*55}")
    print(f"=== {mode.upper()} EVALUATION SUMMARY ({trials} trials) ===")
    print(f"{'='*55}")
    print(f"  Mean Reward   : {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"  Success Rate  : {results['success_rate']:.1f}%")
    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# Rendered evaluation  (single env, qualitative)
# ---------------------------------------------------------------------------

def evaluate_rendered(
    policy_network,
    env: gym.Env,
    network_input_creator: Callable,
    *,
    eval_episodes: int = 5,
    horizon: int = 500,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Run *eval_episodes* independent episodes in a single rendered environment.
    Hidden state is reset at the start of every episode.

    Returns
    -------
    dict with keys:
        episode_rewards        list[float]
        episode_success_pcts   list[float]   (0 or 100, matches W&B convention)
        episode_steps          list[int]
        mean_reward, std_reward, success_rate (%)
    """
    num_actions = determine_action_number(env)
    action_type = determine_action_type(env)

    episode_rewards:      list[float] = []
    episode_success_pcts: list[float] = []
    episode_steps:        list[int]   = []

    policy_network.eval()

    for episode in range(eval_episodes):
        obs, _ = env.reset()
        episode_reward  = 0.0
        ever_succeeded  = False
        done = False
        step_count = 0

        policy_network.reset_hidden_state(batch_size=1, device=device)
        prev_actions, prev_rewards, prev_dones = _init_prev_tensors(env, 1, device)
        network_input = network_input_creator(
            obs, prev_actions, prev_rewards, prev_dones,
            action_type, num_actions, device=device,
        )

        while not done and step_count < horizon:
            with torch.no_grad():
                action = policy_network.get_deterministic_argmax_action(network_input)

            next_obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            step_count += 1

            # Match training script: check key existence, use `or` to latch True
            if 'success' in info:
                ever_succeeded = ever_succeeded or bool(info['success'])

            prev_actions, prev_rewards, prev_dones = _update_prev_tensors(
                action, reward, done, action_type, num_actions, 1, device
            )
            network_input = network_input_creator(
                next_obs, prev_actions, prev_rewards, prev_dones,
                action_type, num_actions, device=device,
            )
            obs = next_obs
            env.render()

        episode_rewards.append(episode_reward)
        episode_success_pcts.append(100.0 if ever_succeeded else 0.0)
        episode_steps.append(step_count)
        print(
            f"[Rendered] Episode {episode + 1}/{eval_episodes} | "
            f"Reward: {episode_reward:.2f} | "
            f"Success: {ever_succeeded} | "
            f"Steps: {step_count}"
        )

    results = dict(
        episode_rewards=episode_rewards,
        episode_success_pcts=episode_success_pcts,
        episode_steps=episode_steps,
        mean_reward=float(np.mean(episode_rewards)),
        std_reward=float(np.std(episode_rewards)),
        success_rate=float(np.mean(episode_success_pcts)),
    )
    _print_summary("Rendered", results, eval_episodes)

    return results


# ---------------------------------------------------------------------------
# Rendered RL² evaluation  (rendered, hidden state persists across episodes
#                            within a trial — resets only between trials)
# ---------------------------------------------------------------------------

def evaluate_rendered_rl2(
    policy_network,
    env_cls,
    tasks: list,
    network_input_creator: Callable,
    *,
    eval_trials: int = 3,
    episodes_per_trial: int = 3,
    horizon: int = 500,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Run *eval_trials* RL² trials with rendering. Each trial:
      - samples one random task from *tasks*
      - spawns a single rendered env for that task
      - runs *episodes_per_trial* episodes, resetting the env each time
        but carrying the hidden state across episodes (RL² protocol)
      - closes the env and resets the hidden state before the next trial

    Parameters
    ----------
    policy_network        : policy network (must support reset_hidden_state)
    env_cls               : MetaWorld env class
    tasks                 : list of MetaWorld task objects to sample from
    network_input_creator : callable — same signature as used in training
    eval_trials           : number of independent trials (one task each)
    episodes_per_trial    : episodes per trial (hidden state carries across)
    horizon               : max steps per episode
    device                : torch device

    Returns
    -------
    dict with keys:
        all_trial_rewards        list[list[float]]
        all_trial_success_pcts   list[list[float]]
        all_episode_rewards      list[float]  (flat)
        all_episode_success_pcts list[float]  (flat)
        all_episode_steps        list[int]    (flat)
        mean_reward, std_reward, success_rate (%)
        trial_mean_reward
    """
    policy_network.eval()

    all_trial_rewards:        list[list[float]] = []
    all_trial_success_pcts:   list[list[float]] = []
    all_episode_rewards:      list[float]       = []
    all_episode_success_pcts: list[float]       = []
    all_episode_steps:        list[int]         = []

    for trial in range(eval_trials):
        print(f"\n{'='*55}\nTrial {trial + 1}/{eval_trials}")

        env = env_cls(render_mode="human")
        env.set_task(random.choice(tasks))

        num_actions = determine_action_number(env)
        action_type = determine_action_type(env)

        # Reset hidden state once per trial — carries across episodes within
        policy_network.reset_hidden_state(batch_size=1, device=device)

        trial_rewards:      list[float] = []
        trial_success_pcts: list[float] = []

        for episode in range(episodes_per_trial):
            obs, _ = env.reset()
            episode_reward = 0.0
            ever_succeeded = False
            done = False
            step_count = 0

            # Re-init prev tensors to signal episode boundary;
            # hidden state is intentionally NOT reset (RL² protocol)
            prev_actions, prev_rewards, prev_dones = _init_prev_tensors(env, 1, device)
            network_input = network_input_creator(
                obs, prev_actions, prev_rewards, prev_dones,
                action_type, num_actions, device=device,
            )

            while not done and step_count < horizon:
                with torch.no_grad():
                    action = policy_network.get_deterministic_argmax_action(network_input)

                next_obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                done = terminated or truncated
                step_count += 1

                # Match training script: check key existence, use `or` to latch True
                if 'success' in info:
                    ever_succeeded = ever_succeeded or bool(info['success'])

                prev_actions, prev_rewards, prev_dones = _update_prev_tensors(
                    action, reward, done, action_type, num_actions, 1, device
                )
                network_input = network_input_creator(
                    next_obs, prev_actions, prev_rewards, prev_dones,
                    action_type, num_actions, device=device,
                )
                obs = next_obs
                env.render()

            success_pct = 100.0 if ever_succeeded else 0.0
            trial_rewards.append(episode_reward)
            trial_success_pcts.append(success_pct)
            all_episode_rewards.append(episode_reward)
            all_episode_success_pcts.append(success_pct)
            all_episode_steps.append(step_count)

            print(
                f"  Episode {episode + 1}/{episodes_per_trial} | "
                f"Reward: {episode_reward:.2f} | "
                f"Success: {success_pct:.1f}% | "
                f"Steps: {step_count}"
            )

        env.close()
        print(
            f"  Trial {trial + 1} summary — "
            f"Mean: {np.mean(trial_rewards):.2f} ± {np.std(trial_rewards):.2f} | "
            f"Success: {np.mean(trial_success_pcts):.1f}%"
        )

        all_trial_rewards.append(trial_rewards)
        all_trial_success_pcts.append(trial_success_pcts)

    flat_rewards      = [r for t in all_trial_rewards      for r in t]
    flat_success_pcts = [s for t in all_trial_success_pcts for s in t]

    results = dict(
        all_trial_rewards=all_trial_rewards,
        all_trial_success_pcts=all_trial_success_pcts,
        all_episode_rewards=all_episode_rewards,
        all_episode_success_pcts=all_episode_success_pcts,
        all_episode_steps=all_episode_steps,
        mean_reward=float(np.mean(flat_rewards)),
        std_reward=float(np.std(flat_rewards)),
        success_rate=float(np.mean(flat_success_pcts)),
        trial_mean_reward=float(np.mean([np.mean(t) for t in all_trial_rewards])),
    )
    _print_summary("Rendered RL²", results, eval_trials)
    return results


# ---------------------------------------------------------------------------
# Rendered multi-task evaluation  (one rendered env per task, qualitative)
# ---------------------------------------------------------------------------

def evaluate_rendered_multitask(
    policy_network,
    env_cls,
    tasks: list,
    network_input_creator: Callable,
    *,
    episodes_per_task: int = 1,
    horizon: int = 500,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Iterate over *tasks*, spawning a fresh rendered env for each one, and run
    *episodes_per_task* independent episodes. Hidden state resets every episode.

    Returns
    -------
    dict with keys:
        task_rewards           list[list[float]]
        task_success_pcts      list[list[float]]
        task_steps             list[list[int]]
        all_rewards            list[float]  (flat)
        all_success_pcts       list[float]  (flat)
        mean_reward, std_reward, success_rate (%)
    """
    policy_network.eval()

    task_rewards:      list[list[float]] = []
    task_success_pcts: list[list[float]] = []
    task_steps:        list[list[int]]   = []

    for task_idx, task in enumerate(tasks):
        print(f"\n{'='*55}")
        print(f"Task variation {task_idx + 1}/{len(tasks)}")

        env = env_cls(render_mode="human")
        env.set_task(task)

        num_actions = determine_action_number(env)
        action_type = determine_action_type(env)

        ep_rewards:      list[float] = []
        ep_success_pcts: list[float] = []
        ep_steps:        list[int]   = []

        for episode in range(episodes_per_task):
            obs, _ = env.reset()
            episode_reward = 0.0
            ever_succeeded = False
            done = False
            step_count = 0

            policy_network.reset_hidden_state(batch_size=1, device=device)
            prev_actions, prev_rewards, prev_dones = _init_prev_tensors(env, 1, device)
            network_input = network_input_creator(
                obs, prev_actions, prev_rewards, prev_dones,
                action_type, num_actions, device=device,
            )

            while not done and step_count < horizon:
                with torch.no_grad():
                    action = policy_network.get_deterministic_argmax_action(network_input)

                next_obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                done = terminated or truncated
                step_count += 1

                # Match training script: check key existence, use `or` to latch True
                if 'success' in info:
                    ever_succeeded = ever_succeeded or bool(info['success'])

                prev_actions, prev_rewards, prev_dones = _update_prev_tensors(
                    action, reward, done, action_type, num_actions, 1, device
                )
                network_input = network_input_creator(
                    next_obs, prev_actions, prev_rewards, prev_dones,
                    action_type, num_actions, device=device,
                )
                obs = next_obs
                env.render()

            ep_rewards.append(episode_reward)
            ep_success_pcts.append(100.0 if ever_succeeded else 0.0)
            ep_steps.append(step_count)
            print(
                f"  Episode {episode + 1}/{episodes_per_task} | "
                f"Reward: {episode_reward:.2f} | "
                f"Success: {ever_succeeded} | "
                f"Steps: {step_count}"
            )

        env.close()
        print(
            f"  Task {task_idx + 1} summary — "
            f"Mean: {np.mean(ep_rewards):.2f} ± {np.std(ep_rewards):.2f} | "
            f"Success: {np.mean(ep_success_pcts):.1f}% "
            f"({sum(s > 0 for s in ep_success_pcts)}/{episodes_per_task})"
        )

        task_rewards.append(ep_rewards)
        task_success_pcts.append(ep_success_pcts)
        task_steps.append(ep_steps)

    flat_rewards      = [r for t in task_rewards      for r in t]
    flat_success_pcts = [s for t in task_success_pcts for s in t]

    results = dict(
        task_rewards=task_rewards,
        task_success_pcts=task_success_pcts,
        task_steps=task_steps,
        all_rewards=flat_rewards,
        all_success_pcts=flat_success_pcts,
        mean_reward=float(np.mean(flat_rewards)),
        std_reward=float(np.std(flat_rewards)),
        success_rate=float(np.mean(flat_success_pcts)),
    )
    _print_summary("Rendered multitask", results, len(tasks))
    return results


# ---------------------------------------------------------------------------
# Batched PPO evaluation  (no rendering, n_envs parallel AsyncVectorEnv,
#                           hidden state resets every episode)
# ---------------------------------------------------------------------------

def evaluate_batched(
    policy_network,
    network_input_creator: Callable,
    env_cls,
    *,
    n_envs: int = 60,
    eval_episodes: int = 20,
    horizon: int = 500,
    evaluate_inside_distribution: bool = True,
    train_tasks=None,
    test_tasks=None,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Run *eval_episodes* episodes across *n_envs* parallel envs (AsyncVectorEnv),
    matching the training setup. Each episode resets all envs and the hidden
    state — standard PPO evaluation protocol.

    Success is reported as the percentage of envs in the batch that ever
    achieved success during the episode, not a binary 0/100 for the whole batch.

    Parameters
    ----------
    policy_network              : policy network (must support reset_hidden_state)
    network_input_creator       : callable — same signature as used in training
    env_cls                     : MetaWorld env class
    n_envs                      : number of parallel envs — should match training
    eval_episodes               : number of independent episodes (each runs n_envs)
    horizon                     : max steps per episode
    evaluate_inside_distribution: True → sample train_tasks, False → test_tasks
    train_tasks / test_tasks    : lists of MetaWorld task objects
    device                      : torch device

    Returns
    -------
    dict with keys:
        episode_mean_rewards  list[float]   mean reward across envs per episode
        episode_success_pcts  list[float]   % of envs that ever succeeded per episode
        episode_steps         list[int]
        mean_reward, std_reward, success_rate (%)
    """
    assert train_tasks is not None or test_tasks is not None, \
        "Provide train_tasks or test_tasks."
    if not evaluate_inside_distribution:
        assert test_tasks is not None, \
            "Provide test_tasks for out-of-distribution evaluation."

    tasks = train_tasks if evaluate_inside_distribution else test_tasks
    dist_label = "IN-dist" if evaluate_inside_distribution else "OOD"

    from gymnasium.vector import AsyncVectorEnv

    def make_env():
        env = env_cls()
        env.set_task(random.choice(tasks))
        return env

    episode_mean_rewards: list[float] = []
    episode_success_pcts: list[float] = []
    episode_steps:        list[int]   = []

    policy_network.eval()

    for episode in range(eval_episodes):
        vec_env = AsyncVectorEnv([make_env for _ in range(n_envs)])

        num_actions = determine_action_number(vec_env)
        action_type = determine_action_type(vec_env)

        obs, _ = vec_env.reset()
        obs = torch.from_numpy(obs).float().to(device)

        episode_rewards = np.zeros(n_envs)
        ever_succeeded  = np.zeros(n_envs, dtype=bool)
        done            = np.zeros(n_envs, dtype=bool)
        step_count      = 0

        # Reset hidden state every episode — PPO protocol
        policy_network.reset_hidden_state(batch_size=n_envs, device=device)
        prev_actions, prev_rewards, prev_dones = _init_prev_tensors(vec_env, n_envs, device)
        network_input = network_input_creator(
            obs, prev_actions, prev_rewards, prev_dones,
            action_type, num_actions, device=device,
        )

        while not done.all() and step_count < horizon:
            with torch.no_grad():
                actions = policy_network.get_deterministic_argmax_action(network_input)

            next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)
            rewards     = np.array(rewards)
            terminateds = np.array(terminateds)
            truncateds  = np.array(truncateds)
            episode_rewards += rewards

            # Percentage of envs that ever succeeded — matches evaluate_batched_rl2
            if 'success' in infos:
                ever_succeeded = ever_succeeded | np.array(infos['success']).astype(bool)

            done = terminateds | truncateds
            step_count += 1

            obs = torch.from_numpy(next_obs).float().to(device)
            prev_actions, prev_rewards, prev_dones = _update_prev_tensors(
                actions, rewards, done, action_type, num_actions, n_envs, device
            )
            network_input = network_input_creator(
                obs, prev_actions, prev_rewards, prev_dones,
                action_type, num_actions, device=device,
            )

        vec_env.close()

        mean_reward = float(np.mean(episode_rewards))
        success_pct = float(ever_succeeded.mean() * 100)

        episode_mean_rewards.append(mean_reward)
        episode_success_pcts.append(success_pct)
        episode_steps.append(step_count)

        print(
            f"[Batched {dist_label}] Episode {episode + 1}/{eval_episodes} | "
            f"Mean Reward: {mean_reward:.2f} | "
            f"Success: {success_pct:.1f}% ({int(ever_succeeded.sum())}/{n_envs} envs) | "
            f"Steps: {step_count}"
        )

    results = dict(
        episode_mean_rewards=episode_mean_rewards,
        episode_success_pcts=episode_success_pcts,
        episode_steps=episode_steps,
        mean_reward=float(np.mean(episode_mean_rewards)),
        std_reward=float(np.std(episode_mean_rewards)),
        success_rate=float(np.mean(episode_success_pcts)),
    )
    _print_summary("Batched", results, eval_episodes)
    return results


# ---------------------------------------------------------------------------
# Batched RL² evaluation  (no rendering, vectorised n_envs parallel envs,
#                           hidden state persists across episodes within a
#                           trial — resets between trials)
# ---------------------------------------------------------------------------

def evaluate_batched_rl2(
    policy_network,
    network_input_creator: Callable,
    task_factory,
    *,
    eval_trials: int = 5,
    episodes_per_trial: int = 10,
    horizon: int = 500,
    n_envs: int = 1,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Run *eval_trials* RL² trials without rendering. Each trial samples a batch
    of *n_envs* parallel envs from *task_factory*, runs *episodes_per_trial*
    episodes across all of them, and carries the hidden state across episodes
    within the trial. Hidden state resets between trials.

    Per-episode metrics are averaged across the env batch.

    Parameters
    ----------
    policy_network        : policy network (must support reset_hidden_state)
    network_input_creator : callable — same signature as used in training
    task_factory          : TaskFactory configured with the desired task set
                            and num_envs matching n_envs
    eval_trials           : number of independent trials
    episodes_per_trial    : episodes per trial (hidden state carries across)
    horizon               : max steps per episode
    n_envs                : number of parallel envs (must match task_factory)
    device                : torch device

    Returns
    -------
    dict with keys:
        all_trial_rewards        list[list[float]]   mean across envs per episode
        all_trial_success_pcts   list[list[float]]   % of envs that ever succeeded
        all_episode_rewards      list[float]  (flat)
        all_episode_success_pcts list[float]  (flat)
        all_episode_steps        list[int]    (flat)
        mean_reward, std_reward, success_rate (%)
        trial_mean_reward
    """
    all_trial_rewards:        list[list[float]] = []
    all_trial_success_pcts:   list[list[float]] = []
    all_episode_rewards:      list[float]       = []
    all_episode_success_pcts: list[float]       = []
    all_episode_steps:        list[int]         = []

    policy_network.eval()

    for trial in range(eval_trials):
        print(f"\n{'='*55}\nTrial {trial + 1}/{eval_trials}  [n_envs={n_envs}]")

        current_env = task_factory.sample()
        num_actions = determine_action_number(current_env)
        action_type = determine_action_type(current_env)

        # Reset hidden state once per trial — carries across episodes within
        policy_network.reset_hidden_state(batch_size=n_envs, device=device)

        trial_rewards:      list[float] = []
        trial_success_pcts: list[float] = []

        for episode in range(episodes_per_trial):
            obs, _ = current_env.reset()
            episode_rewards = np.zeros(n_envs)
            ever_succeeded  = np.zeros(n_envs, dtype=bool)
            done            = np.zeros(n_envs, dtype=bool)
            step_count      = 0

            obs = torch.from_numpy(obs).float().to(device)

            # Re-init prev tensors to signal episode boundary;
            # hidden state is intentionally NOT reset (RL² protocol)
            prev_actions, prev_rewards, prev_dones = _init_prev_tensors(
                current_env, n_envs, device
            )
            network_input = network_input_creator(
                obs, prev_actions, prev_rewards, prev_dones,
                action_type, num_actions, device=device,
            )

            while not done.all() and step_count < horizon:
                with torch.no_grad():
                    actions = policy_network.get_deterministic_argmax_action(network_input)

                next_obs, rewards, terminateds, truncateds, infos = current_env.step(actions)
                rewards     = np.array(rewards)
                terminateds = np.array(terminateds)
                truncateds  = np.array(truncateds)
                episode_rewards += rewards

                # Match training script: check key existence, use `or` to latch True
                if 'success' in infos:
                    ever_succeeded = ever_succeeded | np.array(infos['success']).astype(bool)

                done = terminateds | truncateds
                step_count += 1

                obs = torch.from_numpy(next_obs).float().to(device)
                prev_actions, prev_rewards, prev_dones = _update_prev_tensors(
                    actions, rewards, done, action_type, num_actions, n_envs, device
                )
                network_input = network_input_creator(
                    obs, prev_actions, prev_rewards, prev_dones,
                    action_type, num_actions, device=device,
                )

            mean_reward = float(np.mean(episode_rewards))
            success_pct = float(ever_succeeded.mean() * 100)

            trial_rewards.append(mean_reward)
            trial_success_pcts.append(success_pct)
            all_episode_rewards.append(mean_reward)
            all_episode_success_pcts.append(success_pct)
            all_episode_steps.append(step_count)

            print(
                f"  Ep {episode + 1}/{episodes_per_trial} | "
                f"Mean Reward: {mean_reward:.2f} | "
                f"Success: {success_pct:.1f}% | "
                f"Steps: {step_count}"
            )

        current_env.close()
        print(
            f"  Trial mean: {np.mean(trial_rewards):.2f} | "
            f"Success: {np.mean(trial_success_pcts):.1f}%"
        )

        all_trial_rewards.append(trial_rewards)
        all_trial_success_pcts.append(trial_success_pcts)

    flat_rewards      = [r for t in all_trial_rewards      for r in t]
    flat_success_pcts = [s for t in all_trial_success_pcts for s in t]

    results = dict(
        all_trial_rewards=all_trial_rewards,
        all_trial_success_pcts=all_trial_success_pcts,
        all_episode_rewards=all_episode_rewards,
        all_episode_success_pcts=all_episode_success_pcts,
        all_episode_steps=all_episode_steps,
        mean_reward=float(np.mean(flat_rewards)),
        std_reward=float(np.std(flat_rewards)),
        success_rate=float(np.mean(flat_success_pcts)),
        trial_mean_reward=float(np.mean([np.mean(t) for t in all_trial_rewards])),
    )
    _print_summary("Batched RL²", results, eval_trials)
    return results