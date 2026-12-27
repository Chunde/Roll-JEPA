[← RoboTwin 2.0 guide](README.md) · [MT50](../metaworld/README.md) · [LIBERO](../libero/README.md)

# Environments for joint releases

The three benchmarks share model and trainer code. Keep simulator dependencies in separate Conda environments. You can prepare and train RoboTwin policies in the MT50 environment, then evaluate the resulting checkpoints in RoboTwin.

| Environment | Use | Reference versions |
| --- | --- | --- |
| `libero` | LIBERO rendering and evaluation | MuJoCo 3.3.7, robosuite 1.4.1, Gym 0.26.2 |
| `metaworld` | MT50 rendering, training and evaluation, plus RoboTwin data preparation and training | Python 3.10, PyTorch 2.12.0, torchvision 0.27.0, NumPy 2.2.6, Meta-World 3.1.1, MuJoCo 3.3.0, Gymnasium 1.3.0 |
| `robotwin` | RoboTwin online simulation | Python 3.10, PyTorch 2.4.1+cu121, torchvision 0.19.1+cu121, NumPy 1.26.4, SAPIEN 3.0.0b1, MPLib 0.2.1, Gymnasium 0.29.1 |

Meta-World pins a different MuJoCo version from the [LIBERO reference setup](../libero/README.md#simulator-versions). RoboTwin's MPLib 0.2.1 requires NumPy below 2, and its CUDA extensions depend on the PyTorch build. Installing all three stacks together would change the tested versions.

We follow [LiLa-WAM's evaluation workflow](https://github.com/teee000/LiLa-WAM/blob/339860f65d5cde9e229c037b672889bc4f70497c/README_EVAL.md) by running the policy from a RoboTwin process. The PyTorch 2.7.1 instructions in [LiLa-WAM's training guide](https://github.com/teee000/LiLa-WAM/tree/339860f65d5cde9e229c037b672889bc4f70497c#installation) cover its own training stack. This release uses a ResNet-18 and learned task IDs. It requires neither DINOv3 nor language embeddings.

## Training environment

From the Roll-JEPA root, reuse the [MT50 environment](../metaworld/README.md#environment) and install the training requirements.

```bash
conda activate metaworld
python -m pip install -r benchmarks/robotwin/requirements-train.txt
python -m pip check
python -m unittest benchmarks.robotwin.test_robotwin benchmarks.metaworld.test_mt50
```

For RoboTwin training alone, create a fresh Python 3.10 environment and install only [requirements-train.txt](requirements-train.txt). Use compatible CUDA wheels for the training GPU. The first run fetches torchvision's ImageNet ResNet-18 weights.

## Existing simulator

Use this shortcut if you already have a matching RoboTwin 2.0 installation. Replace the example checkout path and use your simulator's environment name. The original machine used `RoboTwin` with an uppercase R and T.

```bash
conda activate RoboTwin
export ROBOTWIN_ROOT="$HOME/src/RoboTwin"
python -m benchmarks.robotwin.check_env
```

The check verifies the repository revisions, core packages, CUDA extensions, assets, robot description paths and rendering. It does not install or change packages. The evaluator changes the working directory in each child process so the simulator can resolve its assets. Keep the policy in Roll-JEPA.

## New simulator installation

Use a fresh Linux environment and a new simulator checkout. The reference evaluation GPU was an RTX 4090. SAPIEN needs a functioning NVIDIA Vulkan driver. Building the extensions needs a compiler, a CUDA toolkit with `nvcc` compatible with the PyTorch CUDA build, Git and Ninja. Install `unzip` for the assets. See [RoboTwin installation](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) for system prerequisites.

Run from the Roll-JEPA root. Use the same shell for the following blocks.

```bash
export RJ_HOME="$PWD"
export ROBOTWIN_ROOT="$HOME/src/RoboTwin-Roll-JEPA"
conda create -n robotwin python=3.10.19 pip -y
conda activate robotwin
nvcc --version
vulkaninfo --summary
git clone https://github.com/RoboTwin-Platform/RoboTwin.git "$ROBOTWIN_ROOT"
git -C "$ROBOTWIN_ROOT" checkout --detach 5fafb0efb7bab9678796642b05a8939ca1068a47
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r benchmarks/robotwin/requirements.txt
```

Use the pinned [simulator dependencies](requirements.txt) and CUDA source revisions below. They preserve the reference evaluation stack, including SciPy 1.15.3. The command extracting lines 10–48 runs only the two compatibility edits in the [pinned upstream installer](https://github.com/RoboTwin-Platform/RoboTwin/blob/5fafb0efb7bab9678796642b05a8939ca1068a47/script/_install.sh#L10-L48). They update SAPIEN's text encoding and MPLib's screw planner in the active environment. Run this only in the new dedicated environment.

```bash
export MAX_JOBS=4
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47'
git -C "$ROBOTWIN_ROOT" show 5fafb0efb7bab9678796642b05a8939ca1068a47:script/_install.sh | sed -n '10,48p' | bash -e
git clone https://github.com/NVlabs/curobo.git "$ROBOTWIN_ROOT/envs/curobo"
git -C "$ROBOTWIN_ROOT/envs/curobo" checkout --detach ebb71702f3f70e767f40fd8e050674af0288abe8
python -m pip install --no-build-isolation -e "$ROBOTWIN_ROOT/envs/curobo"
python -m pip check
```

Download the [official simulation assets](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) into the new checkout and initialize paths. If you relocate the simulator, rerun `python script/update_embodiment_config_path.py` from its root.

```bash
cd "$ROBOTWIN_ROOT"
bash script/_download_assets.sh
cd "$RJ_HOME"
python -m benchmarks.robotwin.check_env
```

The reference simulator uses the ALOHA-AgileX embodiment, the D435 head camera and per-task [evaluation limits](step_limits.yaml). The evaluator sets the limits in memory. Leave the upstream YAML files unchanged.

To call the simulator while another environment is active, export `ROBOTWIN_PYTHON="$(command -v python)"` while `robotwin` is active. The [two-scene launcher](../../scripts/eval_robotwin.sh) uses this executable. Run standalone evaluation commands with that interpreter or reactivate `robotwin`.
