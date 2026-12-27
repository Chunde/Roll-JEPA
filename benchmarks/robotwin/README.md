[← Roll-JEPA](../../README.md) · [Environment setup](ENVIRONMENT.md) · [Training configuration](../../configs/robotwin_roll_jepa.yaml) · [Per-task results](results.json)

# RoboTwin 2.0 · Bimanual manipulation

This release covers the **non-language policy** trained jointly on 50 tasks. It uses a learned task ID, a 320 × 240 RGB head-camera image and 16 proprioceptive values. The policy predicts 32 bimanual joint-position targets and executes the first 16 before replanning.

## Reference results

The same epoch 18 MLP checkpoint was evaluated on 50 accepted scenes for each of 50 tasks under each condition. These are [recorded results](results.json) from the original run. The project overview rounds them to one decimal place.

| Training scenes | Evaluation scenes | Protocol | Successes | Rate |
| --- | --- | --- | ---: | ---: |
| Clean + randomized | Clean | CR2C | 2,158 / 2,500 | **86.32%** |
| Clean + randomized | Randomized | CR2R | 2,092 / 2,500 | **83.68%** |

The paper reports about 23 hours on one RTX 5090 and 10.9 GB of training GPU memory. The release includes code, task statistics and the evaluation protocol. Obtain the demonstrations and simulator assets separately. Evaluation requires a trained checkpoint.

## Prepare training data

Follow the [training environment setup](ENVIRONMENT.md#training-environment). Run all commands from the Roll-JEPA root. The [LiLa-WAM demonstrations](https://www.modelscope.cn/datasets/yangfan97/LiLa-WAM_RoboTwin2.0_50_task/files) use one ZIP per task. The [archive manifest](archives.json) fixes the source revisions, sizes and SHA-256 checksums. Install `curl` and allow about 500 GiB for archives, HDF5 files and the cache, plus checkpoint space.

```bash
python -m benchmarks.robotwin.download
python -m benchmarks.robotwin.prepare
```

The downloader verifies the archives under `data/robotwin_archives/` and extracts only HDF5 files. A second run skips completed task directories marked with the expected archive digest. If you have already extracted the demonstrations, skip downloading and set `dataset.dataset_dir` in the YAML to the directory containing the task folders. The expected layout is

```text
data/robotwin/
  adjust_bottle/
    demo_clean/data/episode0.hdf5
    demo_randomized/data/episode0.hdf5
  ...
```

### Which frames enter training?

The nominal collection plan used 50 clean and 500 randomized episodes per task (27,500 total). The released archives contain 27,071 HDF5 episodes. The [exclusion list](excluded.txt) records the 265 archive paths absent from the reference training directory. The resulting training set contains **2,450 clean and 24,356 randomized episodes**, totaling **5,005,508 frames** across 50 tasks.

The [preparation script](prepare.py) preserves the source files. It finds consecutive actions whose largest absolute change across the 14 coordinates is below `1e-6` and retains both endpoints of each stationary run. It uses a frame index to read the matching original RGB images. Use `python -m benchmarks.robotwin.prepare --already-cleaned` only if the stationary frames were already removed with this rule.

- `data/robotwin_cache/episodes.json` records the sorted task vocabulary, relative episode paths, file sizes, timestamps, lengths and image offsets.
- `frames.i32` maps each retained frame to the corresponding source frame. `action_state.f32` stores 14 actions and 16 state values per frame. `robotwin_stats.json` records their FP32 min/max bounds.
- Reference verification checks the task, episode and frame counts and a SHA-256 of the ordered action/state vectors. For intentional subset experiments, use separate cache paths and set `dataset.verify_reference: false`. Rebuild after changing files or paths.

The [loader](../../dataloader/robotwin_dataset.py) reads `observation/head_camera/rgb` using the source OpenCV channel convention. State consists of the left pose, left gripper, right pose and right gripper (7 + 1 + 7 + 1). Each action in `joint_action/vector` contains six joints and one gripper per arm. All retained frames are sampled uniformly. The target chunks start at `t` and `t+32`. Padding repeats the last value, and masks exclude invalid actions and future observations.

## Train

```bash
bash scripts/train_robotwin.sh --run_name robotwin
```

The [configuration](../../configs/robotwin_roll_jepa.yaml) follows the model settings embedded in the reference checkpoint. The 26.39M-parameter model uses ImageNet ResNet-18, a four-layer 12-head Adapter with one 384D query, a four-layer 1024-wide action MLP and a three-layer 1024-wide feature MLP. The shared predictor consumes four groups of eight expert actions with gradients through all four steps.

Training uses seed 8, batch 192, 24 epochs, 26,070 updates per epoch and 1,000 warmup steps. ResNet parameters and BatchNorm statistics are frozen for the first three epochs. The two gripper coordinates receive weight 0.2 in the current and future action L1 losses. The checkpoint specifies the gripper weight. For the reduction we follow the task-ID MLP training code and divide the weighted sum by the sum of coordinate weights. The final feature MSE has weight 0.5.

Checkpoints are written at every epoch. To continue from epoch 18, run

```bash
bash scripts/train_robotwin.sh --run_name robotwin --resume checkpoints/robotwin/checkpoint_epoch_18.pt
```

For a short training check, use a separate run name.

```bash
bash scripts/train_robotwin.sh --run_name robotwin_smoke --batch_size 4 --num_workers 0 --stop_epoch 1 --max_batches 1
```

## Evaluate in parallel

Activate the [simulator environment](ENVIRONMENT.md#existing-simulator). Set `ROBOTWIN_ROOT` to the external RoboTwin repository. The [policy](policy.py) loads its architecture, task names and normalization bounds directly from the checkpoint. No training images, feature cache, instruction embeddings or pretrained model download are needed.

```bash
export ROBOTWIN_ROOT="$HOME/src/RoboTwin-Roll-JEPA"
python -m benchmarks.robotwin.check_env
CKPT=checkpoints/robotwin/checkpoint_epoch_18.pt
python eval_robotwin_roll_jepa.py "$CKPT" --tasks click_bell adjust_bottle \
  --trials 1 --workers 2 --output checkpoints/robotwin/smoke
EVAL_WORKERS=4 bash scripts/eval_robotwin.sh "$CKPT"
```

The launcher evaluates `demo_clean` and then `demo_randomized`, parallelizing tasks within each scene type. Reduce the worker count if the GPU runs out of memory. To evaluate one condition, run

```bash
python eval_robotwin_roll_jepa.py "$CKPT" --scene demo_randomized --workers 4
```

- For each task, candidate seeds start at `100000 * (1 + seed)` with default seed 0. The simulator expert must complete the scene successfully. Rejected scenes advance the seed. The policy then receives a fresh reset with the accepted seed. Every accepted policy episode counts toward the denominator.
- The simulator generates an unseen instruction for protocol compatibility. The model receives the task ID. It renders the head camera at replanning boundaries and refreshes observations each step when the simulator randomizes lighting dynamically.
- The policy sends 14D `qpos` commands. A trial counts as a win if the simulator raises `eval_success` within the task's step limit. **The original run used [custom limits](step_limits.yaml)**, including 300 for `adjust_bottle` and 500 for `open_microwave`. These override the checkout's YAML in memory. Use `--limits simulator` with a new `--output` to compare the upstream protocol. Report those scores separately.
- Outputs live in `checkpoints/robotwin/eval/checkpoint_epoch_18/<scene>/`. Each task records accepted seeds, outcomes, step counts and rejected candidates. Repeat the same command to reuse completed tasks. Interrupted tasks restart from their first candidate. See `protocol.json` and `summary.json` for settings and totals.
