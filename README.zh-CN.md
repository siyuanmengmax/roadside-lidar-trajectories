# 双激光雷达路侧目标轨迹提取

[English](README.md) | 中文

从两台路侧 Ouster OS-1-128 激光雷达的原始 pcap 录制中，提取交通参与者（行人、自行车、
小车、大车）的三维检测框和轨迹，并生成带背景底图的鸟瞰（BEV）可视化视频。

检测用的是在 nuScenes 上预训练的 VoxelNeXt，零样本推理，不需要人工标注。两台雷达
各自推理后在框级做晚融合。

```
两台雷达的 pcap
  → 配准（每天一次）：地面拟合 + 两台雷达之间的变换矩阵
  → 逐对估计双雷达时间偏移
  → 逐雷达检测（VoxelNeXt） → 框级晚融合 → h5（框内点云） + csv（检测框）
  → bbox 跟踪 → _tracks.csv（轨迹 + 速度）
  → 背景底图 + BEV 视频
```

## 环境

在 Linux + RTX 4090 上开发和验证：Python 3.11、PyTorch 2.3.1 (CUDA 12.1)、
spconv-cu120 2.3.6、ouster-sdk 0.13.0。

```bash
pip install -r requirements.txt
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cu121
pip install spconv-cu120==2.3.6     # 一定要装 CUDA 版，CPU 版的 spconv 跑不了
```

**OpenPCDet**：检测器基于 [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) 0.6，需要
单独克隆并编译。本项目不复制它的代码，而是通过环境变量 `OPENPCDET_ROOT` 找到它的仓库
根目录（命令行的 `--openpcdet_root` 优先级更高）。建议把这个变量写进 conda 环境，激活
环境时就会自动设置：

```bash
conda env config vars set OPENPCDET_ROOT=/path/to/OpenPCDet
conda activate <你的环境名>   # 重新激活后生效
```

没设置的话，脚本会在启动时报错并提示怎么设。OpenPCDet 0.6 早于 numpy 2，不需要改它的
代码，缺失的 `np.int` 等别名会在导入时自动补上。

**模型权重**：从 OpenPCDet 的 model zoo 下载 nuScenes 的 VoxelNeXt 权重
`cbgs_voxel0075_voxelnext_nds6665.pth`，放到 `checkpoints/` 下。

## 快速开始

处理一天数据的完整步骤（目录约定、每个输出文件的说明、配准弹窗怎么判断、断点续跑、
常见报错）都在 **[NEW_DAY_GUIDE.md](NEW_DAY_GUIDE.md)**。每天的数据按录制日期放：
`pcap/<日期>/one/`（source 雷达）和 `pcap/<日期>/two/`（target 雷达），pcap 和对应的
`.json` 保持原始文件名。下面是命令的骨架：

```bash
DAY=2025-09-18

# 1. 配准：自动挑一对 pcap、取一帧，弹出 Open3D 窗口人工确认。
#    --angle/--x_offset/--y_offset 是初始猜测，对不上就改数字并加 --redo 重跑
python registration.py --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --output_folder_path bin/$DAY --cache_dir bin/$DAY/ts_cache \
  --angle 140 --x_offset 1 --y_offset 12

# 2. 批量检测（先加 --limit 2 试跑）
python batch_pretrained.py --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --merge_matrix_path bin/$DAY/merge_matrix.npy \
  --source_ground_matrix_path bin/$DAY/source_ground_matrix.npy \
  --target_ground_matrix_path bin/$DAY/target_ground_matrix.npy \
  --output_folder bin/$DAY/pretrained --cache_dir bin/$DAY/ts_cache \
  --offset_dir bin/$DAY/offsets --auto_offset --yes

# 3. 跟踪：一次处理全部检测结果
python tracking_pretrained.py --input_dir bin/$DAY/pretrained

# 4.（可选）当天背景底图（一天一张）→ 视频（一次一个文件）
python extract_background.py --h5 bin/$DAY/pretrained/<name>.h5 \
  --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --merge_matrix_path bin/$DAY/merge_matrix.npy \
  --source_ground_matrix_path bin/$DAY/source_ground_matrix.npy \
  --target_ground_matrix_path bin/$DAY/target_ground_matrix.npy \
  --cache_dir bin/$DAY/ts_cache --output bin/$DAY/background.npy
python visualize_tracks_bev.py --tracks_csv bin/$DAY/pretrained/<name>_tracks.csv \
  --input_h5 bin/$DAY/pretrained/<name>.h5
```

两条硬性要求：

- **必须加 `--auto_offset`**。两台雷达没有时钟同步，它们之间的时间偏移每对 pcap 都
  不一样，在一天内能漂移 1 秒以上，不能用一个固定值。
- **同一时间只跑一个 GPU 任务**。多个进程共享一块 GPU 会触发 spconv 的
  `CUDA error: illegal memory access`，而且会连带报废同一进程里排队的其他 pcap 对。

## 输出

每对 pcap 产出一组同名文件（以两者中开始时间较晚的那个 pcap 命名）：

| 文件 | 内容 |
|---|---|
| `<name>.csv` | 每行一个检测框：`frame_id, label, confidence, x, y, z, w, l, h, yaw, num_sensors, ...` |
| `<name>.h5` | 每帧落在检测框内的点（blosc 压缩），以及检测框 |
| `<name>_tracks.csv` | 每行是某帧中的某条轨迹：`track_id, x, y, ..., vx, vy, speed, label` |
| `<name>_tracks_bev.mp4` | 轨迹视频：白色背景、灰色底图点云、按类别着色的框和尾迹 |

坐标系是世界系，即 target 雷达的地面坐标系，地面在 z=0。`label` 的取值：
0=行人，1=自行车，2=小车，3=大车，4=其他。`num_sensors` 表示这个目标被几台雷达
同时检出（1 或 2）。完整字段说明见 [docs/DESIGN.md](docs/DESIGN.md#输出格式)。

h5 只存框内的点，不存全场点云，所以体积比全量点云小两个数量级。视频里的背景
是另外用 `extract_background.py` 生成的。

## 目录结构

```
registration.py            配准：生成 merge_matrix + 两个 ground_matrix
batch_pretrained.py        批量检测入口：扫描配对 pcap、估计偏移、逐对调用下面的单对流程
pipeline_pretrained.py     单对 pcap 的检测流水线
estimate_time_offset.py    双雷达时间偏移估计
extract_background.py      两台雷达各自的静态底图 + 拼接
tracking_pretrained.py     bbox 跟踪
visualize_tracks_bev.py    轨迹视频
visualize_bev.py           检测视频（无跟踪）
src/
  utils/pcap_reader.py     双雷达 pcap 读取、时间对齐（带时间戳索引缓存）
  utils/pcap_pairs.py      按文件名时间给两台雷达的 pcap 配对
  utils/reliability.py     单点可靠度模型
  preprocessing/           地面拟合、配准
  detection/pretrained/    OpenPCDet 检测器封装、框级晚融合
  tracking/bbox_tracker.py 恒速卡尔曼 + IoU/距离关联
  data_collection/         录制 pcap 的脚本（ROS / Ouster SDK）
docs/DESIGN.md             设计决策、参数、实测结果、已知问题
NEW_DAY_GUIDE.md           处理新一天数据的操作手册
```

`pcap/`、`bin/`、`checkpoints/` 存放数据、中间结果和模型权重，不进仓库。

## 性能

在 RTX 4090 上，处理速度大约与录制时长 1:1（1 小时录制约需 1 小时出头），另外每对
pcap 有约 1 分钟的固定开销，主要是加载模型和估计时间偏移。瓶颈在 CPU 解码 pcap，
GPU 推理本身只占约 1/4。

## 已知问题

- **轨迹碎片化**：车辆被遮挡几帧后可能断成两条轨迹，可以调大 `tracking_pretrained.py`
  的 `--max_age`。跟踪器的关联距离门限和最大速度都按类别设定（行人 0.6m、4 m/s；
  小车 3m、30 m/s；见 `src/tracking/bbox_tracker.py`），防止误关联把速度估计带偏。
- **source 雷达覆盖小**：它的视野被建筑遮挡，检出量约为 target 雷达的 1/4。
- **时间偏移估计的分辨率是 50ms**，受 target 雷达的帧间隔限制。根治办法是在采集时
  让两台雷达接同一个 PTP 时钟，见 [docs/DESIGN.md](docs/DESIGN.md#双雷达时间偏移)。
