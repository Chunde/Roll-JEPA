# Roll-JEPA on this machine — reproduction log

Status (2026-12-25 00:52 America/Los_Angeles): **completed a full reproduction
run**. Data preparation passed every check; training completed; the epoch-44
checkpoint scored **1,923 / 2,000 = 96.15%**, versus the published base
checkpoint's **1,934 / 2,000 = 96.70%** (a gap of 11 trials / 0.55 percentage
points, concentrated in `libero_10`). Details and caveats below.

## What is being reproduced

The public artifact is the **base LIBERO policy** described in
[`benchmarks/libero/README.md`](../benchmarks/libero/README.md): one
ResNet-18 policy jointly trained on the 40 tasks of Goal, Spatial, Object and
Long, for 45 epochs with seed 8, evaluated at epoch 44 on 50 trials per task.
The headline target is **1,934 / 2,000 = 96.70%**.

This is the only headline result whose recipe and evaluator are publicly
released. The augmented 97.3% / LIBERO-Plus 86.1% recipe, the ViT
principal-component intervention, the other simulation benchmarks and the
real-robot experiment are not reproducible from this checkout alone.

## Machine and environment

| Component | Observed value |
| --- | --- |
| CPU / RAM | Intel Core i9-13900H, 14 cores / 20 logical threads, 64 GB |
| GPU | NVIDIA GeForce RTX 4090 Laptop GPU, 16 GB (WDDM), driver 596.58 |
| OS | Windows 11 host + WSL2 Ubuntu 24.04, CUDA available in both |
| Disk | ~154 GB free on D: before checkpoints |
| Python | 3.10.16, Windows venv `.venv-win` |
| ML stack | PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 |
| Simulator | robosuite 1.4.1, MuJoCo 3.3.7, gym 0.26.2, bddl 1.0.1 |
| Data stack | NumPy 1.26.4, h5py 3.15.1, OpenCV 4.11.0.86, OmegaConf 2.4.0 |

The machine is not an RTX 5090; the task's published two-hour training time is
therefore not expected to transfer. The model, data, optimizer, batch size,
schedule, seed and trial protocol are kept at their released settings.

### Windows-specific compatibility notes

WSL's EGL/GLFW renderer reports Mesa `llvmpipe` (software), not the NVIDIA GPU.
Rendering 677k frames through it was slow, so the renderer and evaluator were
run natively on Windows, where GLFW selects
`NVIDIA GeForce RTX 4090 Laptop GPU/PCIe/SSE2`.

Two local compatibility patches were required on Windows and do not change the
Roll-JEPA model or training objective:

1. The PyPI `robosuite==1.4.1` wheel omits `robosuite/utils/mujoco.dll` and
   forces `MUJOCO_GL=egl` on Windows. Removed that DLL preload and exempted
   Windows from the forced-EGL branch in
   `robosuite/utils/binding_utils.py`. Rendering then uses the official
   `mujoco` Python bindings through GLFW.
2. LIBERO's `Benchmark.get_task_init_states` calls `torch.load` on NumPy init
   state files. With PyTorch's `weights_only=True` default this fails; changed
   the local LIBERO copy to `torch.load(..., weights_only=False)`. These are
   the benchmark's own published init-state files.

## Data: reconstruction and checks

Official LIBERO raw HDF5s were fetched from the mirror linked by LIBERO's
README, `yifengzhu-hf/LIBERO-datasets` at Hugging Face revision
`f13aa24a3da8c43c7225569f28c562979fa0e35a`, into
`/home/chunde/datasets/roll-jepa/libero_dataset_original`. The LIBERO source
and render toolkit came from the linked ModelScope release (`LIBERO-master.zip`
+ `libero_render_support.zip`). Raw HDF5s occupy 31.46 GB.

The released renderer was run on Windows with 12 workers and its original
settings. It wrote the 224x224 two-camera dataset to
`D:\roll-jepa-render\out`.

| Suite | Episodes | Frames | Last-pre-action-state successes |
| --- | ---: | ---: | ---: |
| libero_10 | 500 | 138,090 | 498 |
| libero_goal | 500 | 63,728 | 498 |
| libero_object | 500 | 74,507 | 500 |
| libero_spatial | 500 | 62,250 | 490 |
| **Total** | **2,000** | **338,575** | **1,986** |

Checks completed successfully:

- `render_224.py --workers 12`: 1,009.7 s, 0 failed blocks; 35.57 GB output.
- `verify_224.py`: all 2,000 episodes checked against raw `states`/`actions`,
  all 677,150 PNGs decoded at 224x224, counts above match the released
  `summary.json`.
- `check_224.py cameras`: all four suites passed pixel equality for both
  cameras and EEF pose.
- `check_224.py loader`: passed current/future observation, action-chunk and
  mask checks for all 2,000 episodes.
- Recalculated `action` and `proprio` min/max/mean/std from the rendered data
  are **exactly equal** to `configs/libero_all_stats_proprio7.json`
  (maximum absolute difference `0.0`).

The verification logs are in [`logs/`](logs/). `stats_computed.json` holds the
recalculated statistics.

## Training

Untouched Roll-JEPA training code, config at
`configs/roll_jepa_windows_local.yaml` (same hyperparameters as
`libero_unfreeze30_roll_jepa.yaml`, dataset paths localized), seed 8:

```powershell
.\.venv-win\Scripts\python.exe -u train_roll_jepa.py `
  --config configs\roll_jepa_windows_local.yaml `
  --run_name roll_jepa_40tasks --seed 8
```

Confirmed at startup: 23,177,662 parameters, 2,000 episodes, 338,575 frames,
40 tasks, batch 192, BF16 autocast, fused AdamW, 1,000 warmup steps, 79,335
total optimizer steps, backbone frozen for epochs 1–29 and unfrozen from 30.
Training started at 18:54:01 PST on 2026-12-24 and its final checkpoint was
saved at 00:19:51 PST on 2026-12-25 (5 h 26 min wall time; the paper reports
about two hours on an RTX 5090).

Checkpoints: `checkpoints/roll_jepa_40tasks/checkpoint_epoch_{4,8,...,44,45}.pt`.
The final epoch-45 training mean loss was 0.072875; the epoch-44 mean was
0.073727. Peak training GPU allocation (process-level steady state) was about
10.9 GB, fitting the 16 GB laptop GPU.

Epoch-44 checkpoint:
`D:\GitHub\Roll-JEPA\checkpoints\roll_jepa_40tasks\checkpoint_epoch_44.pt`
(278,377,639 bytes), SHA-256
`783672F4FA5272D0D4CD6E2DD0D5BC99C3D95AE294643E1A465D0AE66BB64322`.

## Final evaluation

The released parallel evaluator (`eval_parallel_roll_jepa.py`) was run on
Windows with GLFW hardware rendering, 10 workers, seed 8, 50 trials per task,
no video, no skipped chunks (`--chunk_timeout 0`). The epoch-44 checkpoint was
evaluated on 2026-12-25 between 00:20 and 00:52 PST. Every suite reports
`complete=true`, 500 episodes and 0 skipped chunks.

| Suite | Published base, epoch 44 | This machine, epoch 44 | Delta |
| --- | ---: | ---: | ---: |
| LIBERO-Goal | 488/500 = 97.60% | **487/500 = 97.40%** | -1 |
| LIBERO-Spatial | 493/500 = 98.60% | **492/500 = 98.40%** | -1 |
| LIBERO-Object | 493/500 = 98.60% | **495/500 = 99.00%** | +2 |
| LIBERO-10 (Long) | 460/500 = 92.00% | **449/500 = 89.80%** | -11 |
| **Overall** | **1,934/2,000 = 96.70%** | **1,923/2,000 = 96.15%** | **-11 (-0.55 pp)** |

The run reproduces the published result to within 0.55 percentage points but
does **not** reproduce the nominal 96.70% exactly. The shortfall is mostly in
LIBERO-10; the other three suites differ by only 1–2 trials each in either
direction. This is one independent training run on different software and GPU
hardware (PyTorch 2.11/CUDA 12.8 on a Windows-hosted RTX 4090 Laptop rather
than the authors' Linux RTX 5090 stack), so an 11-trial shift is plausible,
not evidence of a broken data or evaluation pipeline. The data pipeline
verification, statistics match, smoke test, and complete evaluation all pass;
no protocol deviation was found. Reaching exactly 1,934/2,000 is not
guaranteed on this machine from this single seed.

Supporting artifacts:

- `reproduction/results/roll_jepa_40tasks_epoch44.json`: aggregate result and
  per-task counts (every suite complete, zero skipped).
- `log/rollout_roll_jepa/roll_jepa_40tasks/libero_goal/checkpoint_epoch_44/success_rates.json`,
  and the corresponding files for `libero_spatial`, `libero_object`,
  `libero_10`: raw evaluator output.
- `reproduction/logs/eval_*_epoch_44.log`: per-suite evaluator logs.
- `reproduction/logs/train_roll_jepa_40tasks.log`: full training log.

The training code (`train_roll_jepa.py`, `models/`, `dataloader/`,
`utils/training.py`) was not changed for this reproduction. The only local
code patches are the two Windows compatibility fixes listed above and the
Windows configs under `configs/`/`reproduction/`.

## What is not reproducible from this release

- The augmented policy (97.3% LIBERO / 86.1% LIBERO-Plus): recipe and evaluator
  are explicitly not in the release.
- The ViT leading-32-PC intervention (113/120): different backbone/trial set,
  and neither that ViT code nor that checkpoint/script is in this checkout.
- RoboTwin 2.0, DexJoCo, Meta-World, and the real-robot experiment: code release
  is listed as planned and those experiments are not runnable from this repo.

All of these are blocked by missing public code/data/evaluators, not by the
machine.

Relevant helper scripts in this directory:

- `download_libero_hf.py`, `render_libero.sh` (WSL/Linux path), Windows
  render config and probe scripts
- `poll_training.ps1` (writes `logs/training_polls.tsv`)
- `evaluate_windows.ps1`, `summarize_results.py`
- `write_local_configs.py` (WSL-local config writer)

As a consistency check, epoch 40 was also evaluated on all 2,000 trials. This
run scored **1,897/2,000 = 94.85%** (Goal 485, Spatial 489, Object 487, Long
436), versus the published epoch-40 row's 1,904/2,000 = 95.20%. Epoch 44 is
better than epoch 40 in both runs (26 trials higher here; 30 trials higher in
the public table), which is consistent with ordinary run-to-run variation
rather than a broken evaluation. The epoch-40 summary is
`reproduction/results/roll_jepa_40tasks_epoch40.json`; epoch 36 was not
evaluated.
