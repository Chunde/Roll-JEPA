[← Roll-JEPA](../../README.md) · [Rendering guide](RENDERING.md) · [Default configuration](../../configs/mt50_roll_jepa_chunk8.yaml)

# Meta-World MT50

Roll-JEPA trains one 28M-parameter policy across 50 Meta-World V3 tasks. **The default policy predicts eight actions and executes the first four before replanning (H4).** It takes a task ID, a 4D proprioceptive state and two 224 × 224 RGB views (`corner` and `behindGripper`).

## Environment

Start from the root of your Roll-JEPA checkout on Linux. Use a separate Conda environment for MT50. Meta-World 3.1.1 requires MuJoCo 3.3.0, while the LIBERO environment uses a different version. The MT50 scripts also check Gymnasium 1.3.0 because the replay and evaluation code depends on the V3 reset behavior.

```bash
conda create -n metaworld python=3.10.20 pip -y
conda activate metaworld
python -m pip install -r benchmarks/metaworld/requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

We tested PyTorch 2.12.0 and torchvision 0.27.0 with CUDA 13.0 wheels. Use matching builds supported by your NVIDIA driver. The first training run downloads pretrained ResNet-18 weights through torchvision. For headless evaluation, install the system EGL libraries and use a GPU with working EGL support.

## Prepare the demonstrations

Install `curl` and reserve at least 80 GiB for the archives, raw files, state snapshots and converted dataset. To reproduce the training images with CPU rendering, install the system OSMesa library and run

```bash
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa bash scripts/prepare_mt50.sh
```

For GPU rendering, run `bash scripts/prepare_mt50.sh` with EGL. The [rendering guide](RENDERING.md) covers local archives, individual stages, camera orientation, frame alignment and checks. A complete dataset contains **2,500 demonstrations and 225,304 frames** in `data/mt50_png/`. Each file stores three cameras. The default model uses only `corner` and `behind`.

## Train and evaluate

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
EVAL_WORKERS=6 bash scripts/train_eval_mt50.sh --run_name mt50
```

The [MT50 launcher](../../scripts/train_eval_mt50.sh) uses [mt50_roll_jepa_chunk8.yaml](../../configs/mt50_roll_jepa_chunk8.yaml). Training runs for 50 epochs with seed 8, batch size 128 and 88,000 optimizer updates. The ResNet-18 backbone and its BatchNorm statistics stay frozen for the first 30 epochs. Training uses the current and future action losses and a future visual feature loss. The shared predictor consumes two expert actions in each of four recurrent steps. Gradients flow through all four steps. Inference uses the current observation and action head only.

Checkpoints, the training configuration and TensorBoard events go to `checkpoints/mt50/`. The trainer saves every five epochs and at each evaluation epoch. At **epochs 40, 44 and 48**, training pauses while six processes evaluate the saved checkpoint at H4, then resumes. Reduce `EVAL_WORKERS` if GPU memory is limited. To train without online evaluation, run

```bash
python train_roll_jepa.py --config configs/mt50_roll_jepa_chunk8.yaml --run_name mt50_train_only
```

To resume after epoch 44, use the same training settings and run

```bash
bash scripts/train_eval_mt50.sh --run_name mt50 \
  --resume checkpoints/mt50/checkpoint_epoch_44.pt
```

Resuming starts at the next epoch. If evaluation was interrupted, first run the standalone evaluator below with that epoch's checkpoint to finish pending episodes.

## Evaluate a checkpoint

```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python eval_metaworld_roll_jepa.py checkpoints/mt50/checkpoint_epoch_48.pt \
  --config checkpoints/mt50/config_roll_jepa.yaml --workers 6
```

For the default architecture, the bundled YAML and [normalization bounds](ada_stats.json) allow evaluation with just the checkpoint. Omit `--config` to use the bundled YAML. Use `--horizon 6` or `--horizon 8` for separate comparisons.

- Each task runs for 50 trials, giving 2,500 episodes per checkpoint. An episode counts as a win if the environment reports success within 500 steps.
- Each trial uses a fresh V3 environment with randomized resets. The seed is `42 + 50 * task_index + trial_index`. Both indices start at zero and tasks follow the sorted [archive manifest](archives.json). NumPy is reseeded immediately before `reset(seed=seed)`.
- The evaluator records the seed, initial observation hash, step count and outcome for each episode. Repeating the same command reuses completed episodes. Choose a fresh `--output` directory if the checkpoint, configuration, device, backend or trial settings change.
- The example writes `checkpoints/mt50/eval/checkpoint_epoch_48_h4/summary.json`. It includes individual task rates, [tier](tiers.json) rates, the task mean and the tier mean. Hardware and rendering backends can affect results.

### Quick check

Before downloading data, run `python -m unittest benchmarks.metaworld.test_mt50` to check the default H4 protocol, gradients through all prediction steps, score averaging and the shared LIBERO policy.

After preparing the data, test one optimizer update and two parallel episodes with a separate run name. These two trials only check that the pipeline runs.

```bash
bash scripts/train_eval_mt50.sh --run_name mt50_smoke --max_batches 1 --stop_epoch 1 \
  --batch_size 4 --num_workers 0
python eval_metaworld_roll_jepa.py checkpoints/mt50_smoke/checkpoint_epoch_1.pt \
  --task assembly-v3 --trials 2 --workers 2 --output checkpoints/mt50_smoke/test
```

For a CPU check, set `MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa` and pass `--device cpu` to the evaluator.

## Results reported in the paper

| Difficulty | Tasks | Success rate |
| --- | ---: | ---: |
| Easy | 28 | 96.4% |
| Medium | 11 | 83.6% |
| Hard | 6 | 89.7% |
| Very hard | 5 | 85.6% |

**By task · 91.7%.** Each of the 50 tasks receives equal weight. This is the result shown in the project overview.

**By tier · 88.8%.** Each of the four difficulty tiers receives equal weight. The easy tier contributes 28/50 of the task average and 1/4 of the tier average. Use the same weighting when comparing methods.
