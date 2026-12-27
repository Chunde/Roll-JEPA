[← MT50 training and evaluation](README.md) · [Preparation code](preparation/) · [Configuration](../../configs/mt50_roll_jepa_chunk8.yaml)

# Prepare the MT50 demonstrations

The input is [AdaPolicy Meta-World Data HDF5](https://www.modelscope.cn/datasets/yangfan97/AdaPolicy-MetaWorld-Data-HDF5/files) on ModelScope. The [manifest](archives.json) fixes the revision, byte count, SHA-256 and episode lengths for each of the 50 task archives. Each task has 50 successful demonstrations. The repository contains code and metadata only. Obtain the data from the source under its terms.

## Run the pipeline

Activate the [MT50 environment](README.md#environment) and run from the repository root. Downloading requires `curl`. Allow at least 80 GiB of free space for preparation and additional space for training checkpoints.

| Default directory | Contents | Approximate size |
| --- | --- | ---: |
| `data/ada_archives/` | Verified tar.gz files | 18.75 GiB |
| `data/ada_raw/` | Original HDF5 episodes | 20 GiB |
| `data/mt50_states/` | Reconstructed pre-action snapshots and `replay.json` | 0.6 GiB |
| `data/mt50_png/` | Three-view HDF5 episodes, training index, normalization and validation report | 27 GiB |

For CPU rendering as used to prepare our training set, install libOSMesa and run

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
REPLAY_WORKERS=4 RENDER_WORKERS=4 VERIFY_WORKERS=4 bash scripts/prepare_mt50.sh
```

For headless GPU rendering, set both environment variables to `egl`. EGL is the script default. The script limits CPU library threads per worker. Reduce worker counts if memory or rendering contexts are limited.

If you already have the archives, put them in `data/ada_archives/` and run the same command. The downloader verifies existing archives before extracting them. To use an **already extracted** dataset, point `RAW` at the directory containing the task folders. This skips downloading, archive verification and extraction.

```bash
RAW=/path/to/ada_raw bash scripts/prepare_mt50.sh --local
```

The expected relative path is `<task>-v3/demo_clean/data/<task>-v3_ep_0000.hdf5` through `_ep_0049.hdf5`. The converted episodes keep these paths. Use a separate output directory for each backend, camera mapping or resolution. To change the output location, copy the YAML, edit `dataset.root` and use `CONFIG=path/to/config.yaml bash scripts/prepare_mt50.sh`. Pass the same file to training with `--config`.

### Run individual stages

The wrapper runs the commands below. When resuming, keep the versions, configuration and rendering backend fixed. Downloads use temporary `.part` files. Reconstruction and rendering rename each temporary HDF5 file after completing the episode. A rerun checks compatible completed files and skips them.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
python -m benchmarks.metaworld.preparation.download
python -m benchmarks.metaworld.preparation.reconstruct --workers 4
python -m benchmarks.metaworld.preparation.render --workers 2
python -m benchmarks.metaworld.preparation.verify --workers 4
python -m benchmarks.metaworld.preparation.check_loader
```

## Frame alignment and state recovery

The demonstrations provide 4D proprioception and actions, but omit full simulator states for individual frames. A 4D hand pose and gripper opening cannot determine all object positions. We separate state recovery from image generation.

1. **Reconstruct once.** Restore the recorded NumPy random state and episode seed. Replay the recorded actions once. Immediately before each action, save MuJoCo's `mjSTATE_INTEGRATION` and site positions. Also save the fixed body positions for the episode. Reject the episode if the maximum absolute proprioception error exceeds `1e-6`, the reward error exceeds `1e-5`, or the task never succeeds. These checks bound observed replay error. They cannot prove exact recovery of every unobserved object pose.
2. **Render independently.** For the first frame, repeat the seeded reset and compare its state and body positions to the first snapshot. Some V3 environments update bodies or targets after their final forward pass during reset. An extra forward pass could change that frame. For each subsequent frame, restore site positions, call `mj_resetData`, `mj_setState` and `mj_forward`, then check the hand pose. Rendering never calls `env.step`. A frame therefore does not inherit integration error from the preceding render.

At index `t`, the images and proprioception are observed **before** action `t`. The reward belongs to the transition caused by that action.

## Cameras and PNG encoding

The [camera helper](../../utils/metaworld_camera.py) is shared by rendering and evaluation. Meta-World 3.1.1 exposes `corner2` as the physical camera used for the `corner1` alias. The converter writes `camera_map` to the file and `mujoco_camera` and `rotation_deg` to each camera group.

| HDF5 key | MuJoCo camera | Rotation | Default policy input |
| --- | --- | ---: | --- |
| `corner` | `corner` | 180° | Yes |
| `behind` | `behindGripper` | 0° | Yes |
| `corner1` | `corner2` | 180° | No |

The converter renders at `inference.render_resolution` (256 × 256), applies the camera rotation, downsamples with OpenCV `INTER_AREA` to `dataset.image_size` (224 × 224) and losslessly encodes the resized pixels as RGB PNG. The file attribute `png_color_order="RGB"` identifies this convention. The two-view policy expects the camera order in the YAML. Adding a third view changes its input width and requires matching weights.

| HDF5 path | Shape and type |
| --- | --- |
| `observation/<camera>/rgb` | T variable-length uint8 buffers, one complete PNG per frame |
| `proprio/state` | T × 4 float32 |
| `joint_action/vector` | T × 4 float32 |
| `reward` | T float32 |

## Validate before training

Verification decodes all **675,912 PNGs** across 225,304 time steps. It checks camera metadata, labels against the original episodes, lengths and normalization bounds. It records the mean and worst per-frame mean absolute pixel errors against the two original views in `verification.json` on a 0–255 scale. The original buffers follow the source's OpenCV channel convention. Renderer differences can change pixel values, so these errors are diagnostics.

Verification publishes `ada_index.json` and `ada_stats.json` in the training directory. The final check reads the first and last samples of one episode per task through the [training loader](../../dataloader/metaworld_dataset.py). It compares RGB pixels with Pillow and checks the current and future state, both eight-action chunks, padding and masks. A successful run prints `Loader passed for 50 tasks, 225304 frames`.
