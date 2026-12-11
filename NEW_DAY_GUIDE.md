# 新一天数据处理指南

给要在 PyCharm Terminal 里跑这套流水线处理新一天数据的同学看的。目标：从两台雷达
的原始 pcap，一路跑到检测结果（h5 + csv）、轨迹，以及可选的可视化视频。

**整体流程一共4步：**

```
1. 配准两台雷达（直接读pcap文件夹，自动取一帧）—— 每天一次
   ↓
2. 批量检测（这一天全部pcap对）—— 耗时最长的一步
   ↓
3. 跟踪（一条命令处理全部检测结果）—— 必做，最终要的轨迹在这一步产出
   ↓
4.（可选）背景底图 + 可视化视频 —— 想看效果时挑几对做
```

---

## 0. 环境准备（一次性）

```bash
conda activate myenv
echo $OPENPCDET_ROOT   # 应该打印出 OpenPCDet 的路径
nvidia-smi             # 确认GPU可见、没有别的进程在占用
```

`OPENPCDET_ROOT` 是检测模型代码（OpenPCDet）所在的位置，已经写进了 `myenv` 环境和
`~/.bashrc`。如果 `echo` 打印出来是空的，批量检测会在启动时报错，这时执行一次：

```bash
conda env config vars set OPENPCDET_ROOT=/home/max/PycharmProjects/lowell_test_pointpillar/OpenPCDet-master
conda deactivate && conda activate myenv
```

**⚠️ 同一时间只能有一个进程用GPU（配准、批量检测都算）。** 两个进程同时用GPU会触发
CUDA崩溃，崩溃时那个进程正在处理的整批任务都可能报废。开始任何一步之前，先用
`nvidia-smi` 确认没有别的进程在占用GPU。跟踪（步骤3）和背景底图（步骤4.1）只用CPU，
不受这个限制。

---

## 目录约定

每天的数据用**录制日期**命名一个目录（`年-月-日`，和 pcap 文件名里的日期一致，按名字
排序就是时间顺序）：

```
pcap/2025-09-18/one/    ← source雷达：这一天全部 .pcap + 对应 .json，原始文件名不用改
pcap/2025-09-18/two/    ← target雷达：同上
bin/2025-09-18/         ← 这一天的所有输出（下面一节逐个说明）
```

**每次打开终端，先设一下这一天的日期**，后面所有命令都用 `$DAY`，直接复制粘贴即可，
不用逐条改路径：

```bash
DAY=2025-09-18
```

> 9月18、19日的数据目前还在旧名字 `pcap/day2`、`pcap/day3`、`bin/day2`、`bin/day3` 下，
> 处理它们时设 `DAY=day2` / `DAY=day3` 即可。

### `bin/$DAY/` 里都有什么

| 文件/目录 | 哪一步生成 | 内容 | 能删吗 |
|---|---|---|---|
| `source_ground_matrix.npy`<br>`target_ground_matrix.npy` | 1 | 4×4矩阵，把每台雷达自己的坐标系变换到"地面在 z=0"的坐标系 | 删了要重新配准 |
| `merge_matrix.npy` | 1 | 4×4矩阵，把 source 的地面坐标系变换到 target 的地面坐标系。target 的地面坐标系就是所有输出用的**世界坐标系** | 删了要重新配准 |
| `registration_params.json` | 1 | 这次配准用的初始值（`--angle` 等），第二天配准可以从这里抄 | 可以，只是记录 |
| `ts_cache/` | 1、2 | 每个 pcap 的时间戳索引（`*_tsindex.pkl`），扫描一遍 pcap 要几十秒，存下来以后秒开 | 可以，删了下次会重新扫描 |
| `offsets/<name>_offset.json` | 2 | 每对 pcap 的双雷达时间偏移估计结果。可以手动加 `override_us` 固定偏移（见常见问题） | 可以，删了会重新估计（每对约1分钟GPU） |
| `pretrained/<name>.h5` | 2 | 每帧**框内的点**（含来自哪台雷达）+ 检测框；文件属性里记着用的时间偏移、模型等 | 删了这一对要重跑检测 |
| `pretrained/<name>.csv` | 2 | 检测框，每行一个框：帧号、类别、置信度、x/y/z、长宽高、朝向、几台雷达检出(`num_sensors`) | 同上 |
| `pretrained/<name>_tracks.csv` | 3 | **最终的轨迹**，每行是某一帧里的某一条轨迹：`track_id`、位置、尺寸、朝向、速度 `vx/vy/speed`、类别 | 可以，重跑步骤3即可 |
| `background_source.npy`<br>`background_target.npy`<br>`background.npy` | 4.1 | 静态背景底图（鸟瞰x/y点）：两台雷达各一张、拼接后一张。视频用 `background.npy` | 可以，只影响视频 |
| `pretrained/<name>_tracks_bev.mp4` | 4.2 | 轨迹视频 | 可以 |
| `pretrained/<name>_bev.mp4` | 4.2 | 检测视频（只有框，没有跟踪） | 可以 |

`<name>` 是这一对 pcap 里**开始得晚的那个**的文件名（去掉 `.pcap`），如
`OS-1-128_122211001621_1024x20_20250918_071456946753`。所有坐标都是世界坐标系（米），
地面 z=0；类别 `label`：0=行人，1=自行车，2=小车，3=大车，4=其他。

磁盘占用参考（9月18日，约12小时录制、66对）：`pretrained/` 约66GB，h5 单个从几MB
（很短的对）到两GB多；其他都很小（`ts_cache` 约45MB）。

---

## 步骤1：配准两台雷达

配准只需要两台雷达**同一时刻的一帧**点云。直接把两个 pcap 文件夹交给 `registration.py`，
初始值在命令行里给，**不用改代码**：

```bash
python registration.py \
  --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --output_folder_path bin/$DAY --cache_dir bin/$DAY/ts_cache \
  --angle 140 --x_offset 1 --y_offset 12
```

脚本会自动：

1. 扫描两个文件夹，按文件名里的时间给 pcap 配对，挑出**时间最早、有重叠**的一对
   （终端会打印用的是哪两个文件、重叠多少秒）
2. 取这一对的第100帧（约第5秒，`--frame_index` 可改），只解码这一帧。第一次运行要先
   扫描这两个 pcap 的时间戳，会多花一点时间；之后有缓存，几秒钟就好
3. 用这一帧做地面拟合和配准（下面的弹窗流程）

如果打印 `这一对的重叠部分不到 100 帧`，或者这一帧里刚好有大车挡住了视野、
红蓝叠加图不好判断，可以加 `--pair_index 1`（换第二早的一对，依此类推）或
`--frame_index 300`（换一个时刻）。

会依次弹出3个Open3D窗口（关掉一个窗口才会弹下一个）：

1. **source雷达地面拟合** —— 地面点和非地面点用不同颜色标出，大致看一眼地面有没有被
   正确识别（不是整个场景都被判成地面，也不是几乎没有地面点）
2. **target雷达地面拟合** —— 同上
3. **红蓝叠加图**（红=source，蓝=target）—— **最关键的一步**。看红蓝两朵点云的建筑
   轮廓、路缘是否大致重合。对上了，脚本会自动跑GICP精修并保存矩阵

### 初始值怎么给

`--angle / --x_offset / --y_offset` 是配准的**初始猜测**：先把 source 绕竖直轴旋转
`angle` 度（**逆时针为正**），再沿 x、y 平移若干米。不需要精确，大致转到差不多的朝向和
位置就行，剩下的由GICP精修。完全对不上的话GICP会收敛到错误的解，所以要先调到大致对上。

**红蓝对不上时**，改命令行里的数字，**加 `--redo`** 重跑：

```bash
python registration.py \
  --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --output_folder_path bin/$DAY --cache_dir bin/$DAY/ts_cache \
  --angle 130 --x_offset 2 --y_offset 10 --redo
```

- `--redo`：忽略已经存在的 `merge_matrix.npy`，用新的初始值重新配准（地面拟合沿用，
  不会再弹前两个窗口）
- `--redo_ground`：连地面拟合也重做（地面窗口里看着不对时用）
- 两个都不加、而矩阵已经存在时，脚本只弹红蓝叠加图让你复核，不会重新配准

参考值（雷达每天的架设位置可能不一样，所以每天都要配一次）：

| 日期 | angle | x_offset | y_offset | 配准后实际旋转 |
|---|---|---|---|---|
| 2025-09-18（day2） | 140 | 1 | 12 | 140.4° |
| 2025-09-19（day3） | −75 | −10 | 7.5 | −73.4° |

每次配准成功后，用的初始值会自动记到 `bin/$DAY/registration_params.json`。新的一天
可以先试前一天的值，对不上再调。

跑完之后 `bin/$DAY/` 下会有 `merge_matrix.npy`、`source_ground_matrix.npy`、
`target_ground_matrix.npy` 三个矩阵文件。

## 步骤2：批量检测

先小范围试跑2对，确认没有报错：

```bash
python batch_pretrained.py \
  --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --merge_matrix_path bin/$DAY/merge_matrix.npy \
  --source_ground_matrix_path bin/$DAY/source_ground_matrix.npy \
  --target_ground_matrix_path bin/$DAY/target_ground_matrix.npy \
  --output_folder bin/$DAY/pretrained \
  --cache_dir bin/$DAY/ts_cache --offset_dir bin/$DAY/offsets \
  --auto_offset --limit 2 --yes
```

确认没问题后，**去掉 `--limit 2`** 再执行一次，就会处理这一天全部的 pcap 对。

- `--auto_offset` 逐对自动估计两台雷达之间的时间偏移，**必须加**（每对的偏移都不一样，
  不能用固定值）
- 运行期间**不要关掉这个终端**，关掉任务就停了。想中途停下，按 `Ctrl+C`
- **已经处理过的 pcap 对会自动跳过**，所以中途停了、断电了，重新执行同一条命令就从
  断点接着跑。想强制重跑某一对，把 `bin/$DAY/pretrained/` 里它的 `.h5` 和 `.csv` 删掉

**耗时参考**：处理速度大致是1:1实时（1小时录制约需1小时出头），加上每对约1分钟的
固定开销（模型加载、偏移估计）。一整天的数据要连续跑十几个小时。

## 步骤3：跟踪（必做）

一条命令处理 `pretrained/` 下全部检测结果，每个 `<name>.csv` 生成一个
`<name>_tracks.csv`：

```bash
python tracking_pretrained.py --input_dir bin/$DAY/pretrained
```

- 只用CPU，不占GPU。半小时左右的一对约1–2分钟，9月18日全天66对实测约45分钟
- 会占满多个CPU核，而批量检测的瓶颈正好是CPU解码pcap，所以**等步骤2跑完再跑**；
  同时跑不会出错，只是两边都变慢
- 已经有 `_tracks.csv` 的文件会自动跳过；改了跟踪参数想全部重跑，加 `--overwrite`
- 只想跟踪单个文件：`--input bin/$DAY/pretrained/<name>.csv`，会打印更详细的统计
  （每类轨迹数、中位速度等）

## 步骤4（可选）：背景底图 + 可视化视频

### 4.1 生成当天的背景底图（每天一次）

检测输出的 h5 为了省磁盘只存了框内的点，直接做视频的话画面里只有框，看不出道路和
路口在哪。所以要先从原始 pcap 里单独做一张**背景底图**：

1. 两台雷达**各自**取一段时间（默认约30秒，每隔20帧取一帧，共30帧）的点云，用步骤1
   的矩阵变换到世界坐标系
2. 每台雷达单独做多帧累积：把点落到 0.15m 的鸟瞰网格里，只保留在 ≥30% 的帧里都被
   占据的格子。建筑、路缘、路面几乎每帧都在，会留下；路过的车和人只短暂占据，会被
   滤掉
3. 把两张底图**拼接**成一张（重叠区域按同一网格去重）

一天只需要做一张，当天所有视频共用。挑当天任意一对**重叠时间超过30秒**、已经跑完检测
的 pcap 对：

```bash
python extract_background.py \
  --h5 bin/$DAY/pretrained/<name>.h5 \
  --source_folder pcap/$DAY/one --target_folder pcap/$DAY/two \
  --merge_matrix_path bin/$DAY/merge_matrix.npy \
  --source_ground_matrix_path bin/$DAY/source_ground_matrix.npy \
  --target_ground_matrix_path bin/$DAY/target_ground_matrix.npy \
  --cache_dir bin/$DAY/ts_cache --output bin/$DAY/background.npy
```

只用CPU，大约半分钟，可以在批量检测还在跑的时候运行。`--h5` 只是用来读出这一对用的
是哪两个 pcap 文件。如果打印 `[提示] pcap重叠部分只够取 N 帧`，说明这一对太短，换一对。

可调参数（一般用默认值就行）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--num_frames` | 30 | 累积多少帧 |
| `--frame_stride` | 20 | 每隔多少帧取一帧（雷达是20Hz，30×20≈30秒） |
| `--static_ratio` | 0.3 | 底图里还残留车辆痕迹就调高（如0.5）；远处点太少就调低 |
| `--voxel_size` | 0.15 | 网格边长（米），调小底图更密 |

拼接后建筑轮廓出现重影、错位，说明步骤1的配准有问题。

### 4.2 视频（一次一个文件）

挑想看的那一对：

```bash
# 轨迹视频（框 + 轨迹ID + 尾迹 + 速度），输出 <name>_tracks_bev.mp4
python visualize_tracks_bev.py \
  --tracks_csv bin/$DAY/pretrained/<name>_tracks.csv \
  --input_h5 bin/$DAY/pretrained/<name>.h5

# 检测视频（只有检测框，不含跟踪），输出 <name>_bev.mp4
python visualize_bev.py --input_h5 bin/$DAY/pretrained/<name>.h5
```

两个脚本都会**自动找到** `bin/$DAY/background.npy` 当底图，启动时打印
`背景底图: .../background.npy (xxxxx 点)`。没找到会提示跳过，视频里就没有底图。也可以用
`--background <路径>` 手动指定，或 `--no_background` 关掉。

配色：**白色背景、灰色底图点云**，深色的框内点，按类别着色的框和尾迹
（红=行人，橙=自行车，绿=小车，蓝=大车，紫=其他）。底图深浅可以用
`--background_color`（默认 `#8c8c8c`）和 `--background_point_size`（默认0.9）调。

---

## 常见问题

**报错 `CUDA error: illegal memory access` / `device-side assert triggered`**
几乎肯定是同时有不止一个进程在用GPU。用 `nvidia-smi` 看看是不是还开着另一个任务（配准、
批量检测，甚至别的项目的训练任务）。确认只有一个进程在用GPU之后，检查
`bin/$DAY/pretrained/` 里有没有异常小的 `.h5`（几KB的是崩溃留下的残留），删掉后重新跑
同一条批处理命令即可。

**视频里两台雷达重叠的区域，同一辆车/同一个人变成了一前一后两个框**
几乎都是这一对用的时间偏移不对：两台雷达看到的是不同时刻的同一个目标，位置错开，
融合时匹配不上，就成了两个单雷达框（运动的目标才会错开，停着的不会）。排查步骤：

1. 看这个h5当初用的偏移：
   `python -c "import h5py,hdf5plugin; print(h5py.File('bin/$DAY/pretrained/<name>.h5','r').attrs['time_offset_us'])"`
2. 和 `bin/$DAY/offsets/<name>_offset.json` 里的估计值、前后相邻几对的偏移比一比。
   重新跑一遍同一条批处理命令也行：已存在的h5如果和当前该用的偏移差超过50ms，会打印
   `警告: 这个h5用的时间偏移是 ...`，最后汇总列出。
3. 不确定哪个偏移对，就用 `pipeline_pretrained.py --time_offset_us <候选值>` 把这一对
   用几个候选偏移各跑一遍（输出到临时目录），比较CSV里 `num_sensors == 2` 的比例：
   偏移对了，这个比例明显最高（9月18日正常是 20–30%），重复框最少。
4. 确定之后，在这一对的 offset json 里加一行 `"override_us": <微秒>`（可再加一行
   `"override_note"` 写明依据），删掉旧的 h5/csv/_tracks.csv/视频，重跑批处理命令。
   有 `override_us` 的对，批处理一律用这个值，`--force_offset` 也不会覆盖它。

9月18日实际遇到过：071456946753 这一对的h5是用旧默认值0.9s跑的（应为+0.52s），重叠区
大量车辆被拆成两个，已按上面的步骤修好，旧文件备份在 `bin/day2/_stale_071456_offset0.9s/`。
短 pcap 对尤其要留意：配对帧不到25帧时自动估计会被判"不可信"改用插值，而插值不一定准
（这一对插值得 +0.224s，正确值是 +0.52s）。

**磁盘空间不够**
一天数据的输出大约60–70GB。开跑前 `df -h` 确认磁盘够用。跑到一半没盘了进程会报错
退出，之前完成的对不受影响，腾出空间后重跑同一条命令续跑即可。

**处理特别慢，是不是卡住了**
正常情况下终端会持续打印每一对的进度条。几分钟以上完全没有新输出，才需要怀疑卡死；
处理本身就慢（接近1:1实时），不代表卡住。
