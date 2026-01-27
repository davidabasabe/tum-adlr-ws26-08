# tum-adlr-8
Project Repository for Project ID 8 in the ADLR Course. Created by Simon Pietsch and David Basabe

Commit and push test

Notes: Conda env with python 3.12, many RL/ML frameworks don't support any newer versions

For GCE: need to install nvidia drivers corresponding to the graphics card used, for example for T4 or so (VM is Debian 12)
Sometime Vscode will have corrupted files, and won't connect after a reboot of the VM. then you need to ssh from terminal, rm -rf ~/.vscode-server, and then try to connect again from vscode. This will fix the connection trouble.


Need to install Box2D, gymnasium, also wandb