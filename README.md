# Dual-LiDAR Roadside Trajectory Extraction

English | [中文](README.zh-CN.md)

Extracts 3D detections and trajectories of road users (pedestrians, cyclists, cars,
large vehicles) from raw pcap recordings of two roadside Ouster OS-1-128 LiDARs, and
renders bird's-eye-view (BEV) videos over a static background map of the scene.

Detection uses VoxelNeXt pre-trained on nuScenes, run zero-shot with no manual
annotation. Each LiDAR is processed separately and the detections are combined at the
box level (late fusion).

```
pcap from two LiDARs
  → registration (once per day): ground fitting + LiDAR-to-LiDAR transform
  → per-pair estimation of the time offset between the two LiDARs
  → per-LiDAR detection (VoxelNeXt) → box-level late fusion
      → h5 (points inside boxes) + csv (boxes)
  → bbox tracking → _tracks.csv (trajectories + velocities)
  → background map + BEV video
```

> The day-to-day operating guide ([NEW_DAY_GUIDE.md](NEW_DAY_GUIDE.md)) and the design
> notes ([docs/DESIGN.md](docs/DESIGN.md)) are written in Chinese.

## Environment

Developed and tested on Linux with an RTX 4090: Python 3.11, PyTorch 2.3.1 (CUDA 12.1),
spconv-cu120 2.3.6, ouster-sdk 0.13.0.

```bash
pip install -r requirements.txt
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install spconv-cu120==2.3.6     # must be the CUDA build; CPU-only spconv will not work
```

**OpenPCDet.** The detector is built on [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)
0.6, which must be cloned and compiled separately. This repository does not vendor it.
Instead, it locates the OpenPCDet repository root through the `OPENPCDET_ROOT`
environment variable (`--openpcdet_root` on the command line takes precedence). Storing
the variable in the conda environment sets it automatically on activation:

```bash
conda env config vars set OPENPCDET_ROOT=/path/to/OpenPCDet
conda activate <your-env>    # re-activate for it to take effect
```

If the variable is missing, the scripts stop at startup and say how to set it.
OpenPCDet 0.6 predates numpy 2; the `np.int`-style aliases it still uses are restored
at import time, so OpenPCDet itself needs no changes.

**Weights.** Download the nuScenes VoxelNeXt checkpoint
`cbgs_voxel0075_voxelnext_nds6665.pth` from the OpenPCDet model zoo into `checkpoints/`.

## Quick start

Each recording day gets its own directories named by date: pcap files from the two
LiDARs go in `pcap/<date>/one/` (source) and `pcap/<date>/two/` (target), each with its
`.json` metadata file and original file name. Outputs go in `bin/<date>/`.

```bash
DAY=2025-09-18

# 1. Registration: picks a pcap pair automatically, decodes one frame, and opens
#    Open3D windows for visual confirmation. --angle/--x_offset/--y_offset are the
#    initial guess; if the clouds do not line up, change them and re-run with --redo
python registration.py --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --output_folder_path bin/$DAY --cache_dir bin/$DAY/ts_cache \
  --angle 140 --x_offset 1 --y_offset 12

# 2. Batch detection (try --limit 2 first)
python batch_pretrained.py --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --merge_matrix_path bin/$DAY/merge_matrix.npy \
  --source_ground_matrix_path bin/$DAY/source_ground_matrix.npy \
  --target_ground_matrix_path bin/$DAY/target_ground_matrix.npy \
  --output_folder bin/$DAY/pretrained --cache_dir bin/$DAY/ts_cache \
  --offset_dir bin/$DAY/offsets --auto_offset --yes

# 3. Tracking, for every detection file at once
python tracking_pretrained.py --input_dir bin/$DAY/pretrained

# 4. (optional) background map for the day (one per day) -> video (one file at a time)
python extract_background.py --h5 bin/$DAY/pretrained/<name>.h5 \
  --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --merge_matrix_path bin/$DAY/merge_matrix.npy \
  --source_ground_matrix_path bin/$DAY/source_ground_matrix.npy \
  --target_ground_matrix_path bin/$DAY/target_ground_matrix.npy \
  --cache_dir bin/$DAY/ts_cache --output bin/$DAY/background.npy
python visualize_tracks_bev.py --tracks_csv bin/$DAY/pretrained/<name>_tracks.csv \
  --input_h5 bin/$DAY/pretrained/<name>.h5
```

Pairs that are already processed are skipped, so an interrupted batch run resumes by
re-running the same command.

Two hard requirements:

- **Always pass `--auto_offset`.** The two LiDARs have no shared clock. The time offset
  between them differs for every pcap pair and drifts by more than a second over a day,
  so no single fixed value works.
- **Run only one GPU job at a time.** Several processes sharing one GPU trigger
  spconv's `CUDA error: illegal memory access`. Because the CUDA context is per
  process, the error also fails every pcap pair still queued in that process.

## Outputs

Each pcap pair produces a set of files sharing one name (the later-starting pcap of
the pair):

| File | Contents |
|---|---|
| `<name>.csv` | One detected box per row: `frame_id, label, confidence, x, y, z, w, l, h, yaw, num_sensors, ...` |
| `<name>.h5` | Per frame, the points inside detected boxes (blosc-compressed), plus the boxes |
| `<name>_tracks.csv` | One track in one frame per row: `track_id, x, y, ..., vx, vy, speed, label` |
| `<name>_tracks_bev.mp4` | Track video: white background, grey background map, boxes and trails coloured by class |

Coordinates are in the world frame, which is the ground frame of the target LiDAR,
with the ground at z = 0. `label`: 0 = pedestrian, 1 = bicycle, 2 = small vehicle,
3 = large vehicle, 4 = other. `num_sensors` is how many LiDARs detected the object
(1 or 2). The full schema is in [docs/DESIGN.md](docs/DESIGN.md#输出格式).

The h5 files keep only the points inside boxes, not the full point clouds, which makes
them two orders of magnitude smaller. The video background comes from a separate map
built by `extract_background.py`.

## Repository layout

```
registration.py            registration: writes merge_matrix + two ground_matrix files
batch_pretrained.py        batch entry point: pairs pcaps, estimates offsets, runs each pair
pipeline_pretrained.py     detection pipeline for a single pcap pair
estimate_time_offset.py    time-offset estimation between the two LiDARs
extract_background.py      per-LiDAR static background maps, merged into one
tracking_pretrained.py     bbox tracking
visualize_tracks_bev.py    track video
visualize_bev.py           detection video (no tracking)
src/
  utils/pcap_reader.py     dual-LiDAR pcap reading and time alignment (with a timestamp index cache)
  utils/pcap_pairs.py      pairs pcaps of the two LiDARs by the times in their file names
  utils/reliability.py     per-point reliability model
  preprocessing/           ground fitting, registration
  detection/pretrained/    OpenPCDet detector wrapper, box-level late fusion
  tracking/bbox_tracker.py constant-velocity Kalman filter + IoU/distance association
  data_collection/         pcap recording scripts (ROS / Ouster SDK)
docs/DESIGN.md             design decisions, parameters, measurements, known issues (Chinese)
NEW_DAY_GUIDE.md           step-by-step guide for processing a new day (Chinese)
```

`pcap/`, `bin/` and `checkpoints/` hold data, intermediate results and model weights,
and are not tracked in git.

## Performance

On an RTX 4090, processing runs at roughly the speed of the recording (an hour of
recording takes a little over an hour), plus a fixed cost of about one minute per pcap
pair for loading the model and estimating the time offset. Decoding pcap on the CPU is
the bottleneck; the GPU is busy only about a quarter of the time.

## Known issues

- **Track fragmentation.** A vehicle occluded for a few frames may be split into two
  tracks; raising `--max_age` in `tracking_pretrained.py` helps. The tracker's
  association distance and maximum speed are set per class (pedestrian 0.6 m and
  4 m/s; small vehicle 3 m and 30 m/s; see `src/tracking/bbox_tracker.py`), so that
  a wrong association cannot drive the velocity estimate away.
- **Limited source-LiDAR coverage.** A building blocks part of the source LiDAR's view,
  and it detects about a quarter as many objects as the target LiDAR.
- **50 ms time-offset resolution,** set by the target LiDAR's frame interval. The
  real fix is to put both LiDARs on a shared PTP clock when recording; see
  [docs/DESIGN.md](docs/DESIGN.md#双雷达时间偏移).
