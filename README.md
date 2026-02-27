# tum-adlr-8
Project Repository for Project ID 8 in the ADLR Course. Created by Simon Pietsch and David Basabe

Commit and push test

Notes: Conda env with python 3.12, many RL/ML frameworks don't support any newer versions

For GCE: need to install nvidia drivers corresponding to the graphics card used, for example for T4 or so (VM is Debian 12)

To use the google automated script to get nvidia stuff going do

curl https://raw.githubusercontent.com/GoogleCloudPlatform/compute-gpu-installation/main/linux/install_gpu_driver.py --output install_gpu_driver.py

sudo python3 install_gpu_driver.py

then reboot, then check for nvidia-smi, and based on that get the pytorch that matches. (Script detects correct GPU, installs correct drivers, correct cuda toolkit for the specific linux distro)

Sometimes Vscode will have corrupted files, and won't connect after a reboot of the VM. then you need to ssh from terminal, rm -rf ~/.vscode-server, and then try to connect again from vscode. This will fix the connection trouble.

To train something for a while on the VM but still be able to disconnect from the local computer, it is recommended to use tmux!

tmux new -s "session_name"
in that terminal, run the training script
to detach from session without stopping it, ctrl+b then d
to go back into the session: tmux attach -s "session_name"


Need to install Box2D, gymnasium, torch (for cuda 12.1 works), metaworld, also wandb

# Casting Sim2Real as Meta-Reinforcement Learning: Advanced Deep Learning for Robotics project, team 8

Project Repository for Project ID 8 in the ADLR Course. Created by Simon Pietsch and David Basabe

## Project Description

Training robotic Reinforcement Learning (RL) policies in simulation offers significant advantages in parallelization, cost-efficiency, and safety. However, the Sim2Real gap — the discrepancy between simulated dynamics and physical reality — often leads to severe performance degradation upon deployment. In this work, we approach this problem through Meta-RL using the RL² framework. By maintaining a recurrent internal state that integrates transition history—including observations, actions, and rewards—the agent performs implicit system identification to adapt its strategy online within a single trial. This approach allows the policy to remain flexible to environmental shifts without requiring manual parameter tuning or explicit modeling of the physical discrepancies.

## Getting Started

To run the code in this repository, the following requirements must be met 

- Use Python 3.12, other Python versions remain untested and we cannot guarantee that they are compatible
- Install a compatible cuda version if you want to use Nvidia GPUs for training
- Get compatible torch for your system. Code is generally agnostic to the device you use (default is cpu), we tested exclusively with cuda 12.1 and the corresponding compatible torch distribution
- Install the following packages:
    - Box2D (pip install Box2D) - necessary for lunar lander continuos environment testing
    - gymnasium (pip install gymnasium) - required generally for any gym environment
    - Metaworld benchmark (pip install metaworld) - required for the final training and testing of RL² policies on ML1
    - wandb (pip install wandb) - required if one wants to log any metrics to W&B. The scripts are generally agnostic to this, a flag is set if one wants to log to W&B and the W&B project and run descriptions are explicitly defined in the training and testing scripts. Before starting a training or testing run, one must first login to W&B to ensure that the script does not throw an error

## Repository Structure

Our repository consists of the following directories and scripts

### RL²

This is the heart of the algorithms we used for Meta-RL. PolicyNetwork and ValueNetwork define mutliple kinds of networks (Feedforward, GRU, GRU with encoder) that were used for the different tests. They were implemented with methods according to what is needed for PPO and RL². PPO is a from scratch implementation of the Proximal Policy Optimisation algorithms paper originally published by OpenAI (see https://arxiv.org/pdf/1707.06347). RL2 is an implementation of the RL² Algorithm as first published by OpenAI and UC Berkeley researchers (see https://arxiv.org/pdf/1611.02779), with some hints taken and changes made according to the online implementation of Lucas Lingle (see https://github.com/lucaslingle/pytorch_rl2). RL² reuses modular methods defined in PPO, as well as defines some own specific methods (such as the GAE computation), that differ from base PPO algorithms. The Task Factory class takes in a specific Metaworld task type and can produce batches of different tasks sampled for each each training iteration (trials in our code). utils and eval_utils are utility functions used to facilitate operations and evaluation of the trained policies.

### Models and Model Testing Scripts

This directories contain example models trained using both vanilla PPO and RL² and their respective testing scripts. Fully trained lunar lander corresponds to normal PPO training (model_testing.py), gru lunar lander solved to RNN PPO training (rnn_model_testing.py), metaworld baseline PPO over ML1 (training on the ML1 training set but with simple PPO) and metaworld baseline PPO over ML1 Solved for One Task Var (training on the ML1 training set for only one task and no other variations and simple PPO) correspond with baseline metaworld ml1 model testing. The reason for training two baselines, was to first ensure that the networks had enough capacity to learn an initial policy for one task variation, before moving to multiple variations to test how PPO fares in that case. 

metaworld mt1 id vs ood model consists of a model trained on MT1, which is the multitask variant of ML1, with the difference that MT1 provides the goal positions of the robot in the observation, while ML1 doesn't. This was important in order to compare simple domain randomisation against meta-learning, as MT1 acts as the domain randomisation case by producing simply variations and not introducing a meta element by hiding the goal positions. This script corresponds to mt1_model_testing.py. metaworld_rl2_ml1_encoder_final_model is the best performing architecture using an encoder at the top of the policy and value networks, yields the best results on ML1, and corresponds to rl2_ml1_encoder_model_testing.py. metaworld_rl2_ml1_first_ever_policy and metaworld_rl2_vanilla_ml1 are vanilla RL² (no encoder) policies trained on the ML1 benchmark, useful for comparing against domain randomisation and the encoder augmented RL² variant; they correspond to rl2_ml1_model_testing.py. Finally, for the sake of experimenting, an ML10 testing script and model are included; as ML10 is a much harder task with other challenges, it was not the focus of this project and so these are not as relevant for the rest of the code.

### Model Training Scripts.

Almost all training scripts follow very similar pipelines. PPO_train and PPO_rnn_train are there for lunar lander examples in FF and RNN versions of the policy and value networks. They helped to establish the functionality of our initial PPO algorithm. PPO_rnn_metaworld_baseline_train serves as a baseline for training with vanilla PPO an RNN policy and check its performance on the ML1 Benchmark. rl2_ml1_encoder_training_script trains the best architecture RL² policies, including an encoder to augment the inputs, and uses a pipeline especially created for the RL² algorithm. The vanilla ml1 and ml10 training scripts follow the examples of the encoder ml1 one, but differing by using a simpler architecture that perform worse than the encoder augmented one. Last but not least, the mt1 training script differs specifically from the others by using the MT1 benchmark, which uses the same task variations as ML1 but does provide goal positions to the policy as opposed to the ML1 benchmark. This serves as a way to test domain randomisation. As the MT1 benchmark does not have separate train and test task sets, we artificially separated 10 tasks in order to be able to test a policy trained with PPO on simple domain randomisation against tasks it has never seen before (out of distribution) and compare it to the adaptivity of the RL² trained policies. Here it is very important to note, that the MT1 tests must be initiated with a specific seed, and then the same ssed must be used to initiate MT1 also in the training script in order to get the same tasks in the train and test task sets. This is because every new instantiation of MT1 reshuffles the tasks, making reproducibility impossible if a seed is not given beforehand.

### Functionality Tests

This directory simply contains files that test for syntax correctness in our code, for example ensuring that inputs and outputs of our methods have correct dimensions, etc.

### Outdated

These are old implementations that are obsolete, would not work anymore with the current implementation, and have been kept only for the sake of having a history of past implementations in the repository

## Different branches

The main branch contains the latest code corresponding to the final results of our projected presented in both our poster session and the final report. Besides this, the following branches exist:

### Monte Carlo Prototype 

Before the Encoder Augmentation trick, we tried to implement a straightforward Monte Carlo Dropout technique on our Networks in order to calculate Mutual Information and so try to guide a more meaningful exploration phase for the policy. The idea was to use MI for the policy to notice which actions in continuous space lower uncertainty the most in order to accelerate learning. Due to time constraints and the complexity of the topic, we left this branch at a certain point, as it was unrealistic to manage meaningful results.

### Original PPO

This is our original PPO implementation before we started with RL². We kept this as legacy code.

### POMDP Lunar Lander

This branch's purpose was to test our RNN policy and value function implementations. We artificially created a POMDP Lunar Lander environment by taking out the velocity measurements from the Lunar Lander Env observations and tested normal FF against RNN policies. The result was a failing FF policy, but an RNN that can deduce the velocity of the lander from its memory of past positions, managing to solve the environment and proving the correct functionality of the network implementations

### RL² Lunar Lander

This branch was created to try and recreate a Lunar Lander RL² setting by modifying the properties of the environment, such as wind power, gravity, turbulence, without these being told to the policy through the observations in order to force the policy to learn to adapt to different physical parameters, such as in Sim2Real situations. The training and testing scripts, as well as one inital trained policy, remain in the branch. We used this as a first test before moving on to Metaworld.


