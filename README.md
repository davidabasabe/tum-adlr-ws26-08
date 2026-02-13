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