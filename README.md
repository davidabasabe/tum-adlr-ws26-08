# Casting Sim2Real as Meta-Reinforcement Learning: Advanced Deep Learning for Robotics project, team 8

Project repository for Project ID 8 in the ADLR course, created by Simon Pietsch and David Basabe.

## Project Description

Training robotic Reinforcement Learning (RL) policies in simulation offers significant advantages in parallelization, cost-efficiency, and safety. However, the Sim2Real gap — the discrepancy between simulated dynamics and physical reality — often leads to severe performance degradation upon deployment. In this work, we approach this problem through Meta-RL using the RL² framework. By maintaining a recurrent internal state that integrates transition history—including observations, actions, and rewards—the agent performs implicit system identification to adapt its strategy online within a single trial. This approach allows the policy to remain flexible to environmental shifts without requiring manual parameter tuning or explicit modeling of the physical discrepancies.

## Results

We evaluated our RL² implementation on the Meta-World ML1 benchmark, comparing vanilla RL², an encoder-augmented RL² architecture, and a non-recurrent PPO policy trained using domain randomisation.

Our main findings were:

Generalisation: The vanilla RL² policy achieved similar performance on familiar and previously unseen task instances, with a success-rate difference of approximately 2%.

Encoder augmentation: Introducing an expansion-based MLP encoder improved the evaluation success rate on unseen tasks by approximately 23% compared to vanilla RL².
![Training results](docs/figures/rl2_ml1_eval_successes_ood_batched_comparison_of_encoder_vs_no_encoder.png)

Comparison with domain randomisation: While the non-recurrent PPO baseline initially showed higher sample efficiency, both RL² variants eventually surpassed it. Vanilla RL² achieved approximately 40% higher success rates on unseen tasks, while the encoder-augmented variant reached success rates close to 100%.
![Training results](docs/figures/rl2_ml_vs_domain_rando_training_mean_rewards.png)


We also conducted multiple training runs to assess the reproducibility of the encoder-augmented architecture's performance.

For a detailed analysis, including training curves, evaluation results, and comparisons between architectures, see our project report.

## Getting Started

To run the code in this repository, the following requirements must be met:

- Use Python 3.12. Other Python versions remain untested, and we cannot guarantee that they are compatible.
- Install a compatible CUDA version if you want to use NVIDIA GPUs for training.
- Get a compatible PyTorch version for your system. The code is generally device-agnostic (the default is CPU). We tested exclusively with CUDA 12.1 and the corresponding compatible PyTorch distribution.
- Install the following packages:
    - Box2D (pip install Box2D) – necessary for continuous LunarLander environment testing.
    - Gymnasium (pip install gymnasium) – generally required for any Gymnasium environment.
    - Meta-World benchmark (pip install metaworld) - required for the final training and testing of RL² policies on ML1.
    - wandb (pip install wandb) – required if you want to log metrics to W&B. The scripts are generally agnostic to this; a flag enables W&B logging, and the W&B project and run descriptions are explicitly defined in the training and testing scripts. Before starting a training or testing run, you must first log in to W&B to ensure that the script does not throw an error.

## Repository Structure

Our repository consists of the following directories and scripts:

### RL²

This is the heart of the algorithms we used for Meta-RL. PolicyNetwork and ValueNetwork define multiple kinds of networks (feedforward, GRU, GRU with encoder) that were used for the different tests. They were implemented with methods according to what is needed for PPO and RL². PPO is a from-scratch implementation of the Proximal Policy Optimisation algorithm paper originally published by OpenAI (see https://arxiv.org/pdf/1707.06347). RL2 is an implementation of the RL² algorithm as first published by OpenAI and UC Berkeley researchers (see https://arxiv.org/pdf/1611.02779), with some hints taken and changes made according to the online implementation of Lucas Lingle (see https://github.com/lucaslingle/pytorch_rl2). RL² reuses modular methods defined in PPO, as well as defining some specific methods of its own (such as the GAE computation) that differ from those in the base PPO algorithm. The Task Factory class takes in a specific Meta-World task type and can produce batches of different tasks sampled for each training iteration (trials in our code). utils and eval_utils are utility functions used to facilitate operations and the evaluation of the trained policies.

### Models and Model Testing Scripts

These directories contain example models trained using both vanilla PPO and RL² and their respective testing scripts. Fully trained LunarLander corresponds to normal PPO training (model_testing.py), while GRU LunarLander Solved corresponds to RNN PPO training (rnn_model_testing.py). Meta-World Baseline PPO over ML1 (training on the ML1 training set using simple PPO) and Meta-World Baseline PPO over ML1 Solved for One Task Var (training on the ML1 training set for only one task, without other variations, using simple PPO) correspond to baseline Meta-World ML1 model testing. The reason for training two baselines was to first ensure that the networks had enough capacity to learn an initial policy for one task variation before moving to multiple variations to test how PPO fares in that case. 

The Meta-World MT1 ID vs. OOD model consists of a model trained on MT1, which is the multitask variant of ML1. The difference is that MT1 provides the robot's goal positions in the observation, while ML1 does not. This was important in order to compare simple domain randomisation against meta-learning, as MT1 acts as the domain randomisation case by producing variations only and not introducing a meta-element by hiding the goal positions. This script corresponds to mt1_model_testing.py. The metaworld_rl2_ml1_encoder_final_model is the best-performing architecture using an encoder at the top of the policy and value networks. It yielded the best results on ML1 and corresponds to rl2_ml1_encoder_model_testing.py. metaworld_rl2_ml1_first_ever_policy and metaworld_rl2_vanilla_ml1 are vanilla RL² (no encoder) policies trained on the ML1 benchmark, useful for comparing against domain randomisation and the encoderaugmented RL² variant; they correspond to rl2_ml1_model_testing.py. Finally, an ML10 testing script and model are included for experimentation. Since ML10 is a much harder task with additional challenges, it was not the focus of this project, and these files are therefore less relevant to the rest of the code.

### Model Training Scripts.

Almost all training scripts follow very similar pipelines. PPO_train and PPO_rnn_train are used for LunarLander examples with FF and RNN versions of the policy and value networks. They helped to establish the functionality of our initial PPO algorithm. PPO_rnn_metaworld_baseline_train serves as a baseline for training an RNN policy with vanilla PPO and checking its performance on the ML1 benchmark. rl2_ml1_encoder_training_script trains RL² policies using the best-performing architecture, which includes an encoder to augment the inputs, and uses a pipeline specifically designed for the RL² algorithm. The vanilla ML1 and ML10 training scripts follow the example of the encoder-based ML1 training script but differ by using a simpler architecture that performs worse than the encoder-augmented one. Last but not least, the MT1 training script differs from the others by using the MT1 benchmark, which uses the same task variations as ML1 but provides goal positions to the policy, unlike the ML1 benchmark. This serves as a way to test domain randomisation. As the MT1 benchmark does not have separate training and testing task sets, we artificially set aside 10 tasks to test a policy trained with PPO using simple domain randomisation against tasks it has never seen before (out-of-distribution) and compare its performance to the adaptivity of RL²-trained policies. Here, it is very important to note that the MT1 tests must be initialized with a specific seed, and the same seed must then also be used to initialize MT1 in the training script to obtain the same tasks in the training and testing task sets. This is because every new instantiation of MT1 reshuffles the tasks, making reproducibility impossible if a seed is not given beforehand.

### Functionality Tests

This directory simply contains files that test the correctness of our code, for example, by ensuring that the inputs and outputs of our methods have the correct dimensions.

### Outdated

These are old implementations that are obsolete, would no longer work with the current implementation, and have been kept only to preserve a history of past implementations in the repository.

## Different branches

The main branch contains the latest code corresponding to the final results of our project, presented in both our poster session and the final report. Besides this, the following branches exist:

### Monte Carlo Prototype 
Before the encoder augmentation approach, we tried to implement a straightforward Monte Carlo Dropout technique on our networks to calculate mutual information and use it to guide a more meaningful exploration phase for the policy. The idea was to use MI to enable the policy to identify which actions in the continuous action space reduce uncertainty the most and thereby accelerate learning. Due to time constraints and the complexity of the topic, we stopped working on this branch at a certain point, as achieving meaningful results was unrealistic.

### Original PPO

This is our original PPO implementation from before we started working on RL². We kept this as legacy code.

### POMDP Lunar Lander

This branch's purpose was to test our RNN policy and value function implementations. We artificially created a POMDP LunarLander environment by removing the velocity measurements from the LunarLander environment observations and tested standard FF policies against RNN policies. The result was a failing FF policy, whereas the RNN was able to deduce the lander's velocity from its memory of past positions, successfully solving the environment and demonstrating the correct functionality of the network implementations.

### RL² Lunar Lander

This branch was created to try to recreate a LunarLander RL² setting by modifying the properties of the environment, such as wind power, gravity, and turbulence, without providing this information to the policy through its observations, forcing the policy to adapt to different physical parameters, as in Sim2Real situations. The training and testing scripts, as well as one initial trained policy, remain in the branch. We used this as a first test before moving on to Meta-World.


