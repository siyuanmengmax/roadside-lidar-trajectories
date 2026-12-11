# 新一天数据处理指南

给要在 PyCharm Terminal 里跑这套流水线处理新一天数据的同学看的。目标：从两台雷达
的原始 pcap，一路跑到检测结果（h5 + csv），再到轨迹和可视化。

**整体流程一共3步：**

```
1. 配准两台雷达（直接读pcap文件夹，自动取一帧；生成 merge_matrix.npy + 两个 ground_matrix.npy）
   —— 每天只需做一次
   ↓
2. 批量检测（正式处理这一天全部pcap对）—— 耗时最长的一步
   ↓
3.（可选）生成当天背景底图（两台雷达各一张，拼接成一张）→ 跟踪 → 带底图的可视化视频
```

第1步（配准）每天的数据只需要做**一次**，做完之后处理这一天所有pcap对都复用同一份
配准结果。如果雷达架设位置没变，甚至可以直接复用之前某一天已经配好的矩阵文件——
不确定的话优先按下面流程重新配一次，不费太多时间。

---

## 0. 环境准备（一次性）

```bash
conda activate myenv
echo $OPENPCDET_ROOT   # 应该打印出 OpenPCDet 的路径
nvidia-smi             # 确认GPU可见、没有别的进程在占用
```

`OPENPCDET_ROOT` 是检测模型代码（OpenPCDet）所在的位置，已经写进了 `myenv` 环境，
激活环境就会自动设置。如果 `echo` 打印出来是空的，批量检测会在启动时报错，这时执行
一次下面的命令，然后重新 `conda activate myenv`：

```bash
conda env config vars set OPENPCDET_ROOT=/home/max/PycharmProjects/lowell_test_pointpillar/OpenPCDet-master
```

**⚠️ 全程只允许同一时间跑一个处理任务（无论是配准还是批量检测）。** 两个进程同时用
GPU会触发CUDA崩溃，而且一旦崩溃，崩溃时那个进程正在处理的整批任务都可能报废，需要
重跑。开始任何一步之前，先用 `nvidia-smi` 或 `ps aux | grep python` 确认没有别的相关
进程还在跑。

## 目录约定

建议每天的数据放到独立子目录里，不要和别的天混在一起（避免互相覆盖配准文件）：

```
pcap/day2/one/          ← source雷达：这一天全部 .pcap + 对应 .json，原始文件名不用改
pcap/day2/two/          ← target雷达：同上
bin/day2/                ← 这一天的配准结果、offset缓存都放这里
bin/day2/pretrained/     ← 最终输出：h5 + csv
bin/day2/background.npy  ← 可视化用的背景底图（步骤3.1生成）
```

下面所有命令里的 `day2` 换成你实际处理的这一天的名字即可（比如 `day2`、`0925` 都行，
只要前后一致）。

---

## 步骤1：配准两台雷达

配准只需要两台雷达**同一时刻的一帧**点云，不用事先把 pcap 转成 bin，也不用手动
改时间戳。直接把两个 pcap 文件夹交给 `registration.py`：

```bash
python registration.py \
  --source_folder pcap/day2/one \
  --target_folder pcap/day2/two \
  --output_folder_path bin/day2 \
  --cache_dir bin/day2/ts_cache
```

脚本会自动：

1. 扫描两个文件夹，按文件名里的时间给 pcap 配对，挑出**时间最早、有重叠**的一对
   （终端会打印用的是哪两个文件、重叠多少秒）
2. 从这一对里取第100帧（约第5秒，`--frame_index` 可改），只解码这一帧。第一次运行
   要先扫描这两个pcap的时间戳，会多花一点时间；之后有缓存，几秒钟就好
3. 用这一帧做地面拟合和配准（下面的弹窗流程）

`--cache_dir` 和步骤2批量检测用同一个目录，这样扫描 pcap 得到的时间戳索引可以给
批量检测直接复用。

如果打印 `这一对的重叠部分不到 100 帧`，或者这一帧里刚好有大车挡住了视野、
红蓝叠加图不好判断，可以加 `--pair_index 1`（换第二早的一对，依此类推）或
`--frame_index 300`（换一个时刻）重跑。

会依次弹出3个Open3D窗口（关掉一个窗口才会弹下一个）：

1. **source雷达地面拟合** —— 会把识别出的地面点和非地面点用不同颜色标出来，
   大致看一眼地面有没有被正确框出来（不是整个场景都被判成地面，也不是几乎没有
   地面点）
2. **target雷达地面拟合** —— 同上
3. **红蓝叠加图**（红=source，蓝=target）—— **这是最关键的一步**。两朵点云已经
   各自转换到"地面=z0"的坐标系，现在检查红蓝两朵点云的建筑物轮廓、地面网格线
   是否大致重合。对上了说明配准基本可信，脚本会自动继续跑GICP精修并保存矩阵文件。

**如果红蓝对不上**（明显错位、旋转角度不对）：

- 打开 `registration.py`，找到 `initial_params = {` 这几行（在文件末尾的参数设置部分）：
  ```python
  initial_params = {
      "angle": 140,      # 顺时针旋转角度（度）
      "x_offset": 1,     # x方向平移（米）
      "y_offset": 12,    # y方向平移（米）
  }
  ```
- 这三个数字是配准的"初始猜测值"，不需要精确，大致把两朵点云转到差不多的朝向和
  位置就行，剩下的由自动的GICP算法去精修对齐。可以先估计一下两台雷达实际架设时
  大概转了多少度、相对位置差多少米，改这三个数再重新跑上面那条命令，反复调整
  直到红蓝点云大致对上为止。
- 对得越准，后续GICP精修的最终效果越好；完全对不上GICP大概率会收敛到错误的解。

跑完之后会在 `bin/day2/` 下生成三个文件：

```
bin/day2/merge_matrix.npy
bin/day2/source_ground_matrix.npy
bin/day2/target_ground_matrix.npy
```

**注意**：如果这三个文件已经存在，`registration.py` 会直接读取已有文件、只做红蓝
叠加图的复核，不会重新配准。想重新配准的话，先把 `bin/day2/` 下这三个 `.npy` 文件
删掉再重新跑。

## 步骤2：批量检测

正式处理这一天全部pcap对。先小范围试跑2对，确认没有报错：

```bash
python batch_pretrained.py \
  --source_folder pcap/day2/one \
  --target_folder pcap/day2/two \
  --merge_matrix_path bin/day2/merge_matrix.npy \
  --source_ground_matrix_path bin/day2/source_ground_matrix.npy \
  --target_ground_matrix_path bin/day2/target_ground_matrix.npy \
  --output_folder bin/day2/pretrained \
  --cache_dir bin/day2/ts_cache \
  --offset_dir bin/day2/offsets \
  --auto_offset --limit 2 --yes
```

`--auto_offset` 是逐对自动估计双雷达之间的时间偏移，**必须加**（不同pcap对之间的
时间偏移不一样，不能用固定值）。

确认没问题后，跑全量。建议用 `nohup` 挂后台，这样关掉终端/断开连接也不会中断：

```bash
nohup python batch_pretrained.py \
  --source_folder pcap/day2/one \
  --target_folder pcap/day2/two \
  --merge_matrix_path bin/day2/merge_matrix.npy \
  --source_ground_matrix_path bin/day2/source_ground_matrix.npy \
  --target_ground_matrix_path bin/day2/target_ground_matrix.npy \
  --output_folder bin/day2/pretrained \
  --cache_dir bin/day2/ts_cache \
  --offset_dir bin/day2/offsets \
  --auto_offset --yes \
  > bin/day2/batch.log 2>&1 &
```

查看进度：

```bash
tail -f bin/day2/batch.log
```

`Ctrl+C` 退出 `tail` 不会中断后台任务（任务是靠 `nohup ... &` 挂起的，跟 `tail` 是
两回事）。想彻底停掉任务：`ps aux | grep batch_pretrained` 找到进程号，`kill <pid>`。

**已经处理过的pcap对会自动跳过**（除非加 `--force`），所以：

- 任务中途意外中断（断电、重启），直接重新执行同一条 `nohup ...` 命令就能从断点
  接着跑，不用担心重复处理，也不用手动记录跑到哪了
- 想强制重跑某一对，把 `bin/day2/pretrained/` 里对应的 `.h5` 和 `.csv` 删掉再重跑

**耗时参考**：处理速度大致是1:1实时（处理1小时录制数据约需1小时出头），加上每对
固定的开销（模型加载、偏移估计等，约1分钟/对）。一整天数据（几百分钟录制、几十对
pcap）预计连续跑十几个小时，别惊讶。

## 步骤3（可选）：跟踪 + 可视化

### 3.1 生成当天的背景底图（每天一次）

检测输出的 h5 为了省磁盘只存了框内的点，直接做视频的话画面里只有框，看不出道路和
路口在哪。所以要先从原始 pcap 里单独做一张**背景底图**：

1. 两台雷达**各自**取一段时间（默认约30秒，每隔20帧取一帧，共30帧）的点云，变换到
   同一个世界坐标系（用的就是步骤1的配准矩阵）
2. 每台雷达单独做多帧累积：把点落到 0.15m 的鸟瞰网格里，只保留在 ≥30% 的帧里都
   被占据的格子。建筑、路缘、路面几乎每帧都在，会被留下；路过的车和人只短暂占据，
   会被滤掉。这样就得到两张各自的静态底图
3. 把两张底图**拼接**成一张（重叠区域按同一网格去重）

同一天雷达位置不动、配准矩阵也一样，所以**一天只需要做一张**，当天所有 pcap 对的
视频都共用它。挑当天任意一对**重叠时间超过30秒**的 pcap（已经跑完检测、有 `.h5`
的那种）来做：

```bash
python extract_background.py \
  --h5 bin/day2/pretrained/OS-1-128_122211001621_1024x20_20250918_091501002246.h5 \
  --source_folder pcap/day2/one \
  --target_folder pcap/day2/two \
  --merge_matrix_path bin/day2/merge_matrix.npy \
  --source_ground_matrix_path bin/day2/source_ground_matrix.npy \
  --target_ground_matrix_path bin/day2/target_ground_matrix.npy \
  --cache_dir bin/day2/ts_cache \
  --output bin/day2/background.npy
```

只用 CPU 解码，不占 GPU，**可以在批量检测还在后台跑的时候运行**，大约半分钟。
跑完会生成三个文件：

```
bin/day2/background_source.npy   ← source雷达自己的底图
bin/day2/background_target.npy   ← target雷达自己的底图
bin/day2/background.npy          ← 两张拼接后的底图（可视化脚本用这个）
```

`--h5` 的作用只是从 h5 里读出这一对用的是哪两个 pcap 文件，不会用到 h5 里的检测
结果。如果打印出 `[提示] pcap重叠部分只够取 N 帧`，说明这一对太短，换一对更长的
重新跑。

可调参数（一般用默认值就行）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--num_frames` | 30 | 累积多少帧 |
| `--frame_stride` | 20 | 每隔多少帧取一帧（雷达是20Hz，30×20≈30秒） |
| `--static_ratio` | 0.3 | 底图里还残留车辆痕迹就调高（如0.5）；远处点太少就调低 |
| `--voxel_size` | 0.15 | 网格边长（米），调小底图更密 |

想单独看两台雷达各自的底图和拼接效果，可以把 `background_source.npy` /
`background_target.npy` / `background.npy` 分别画出来对比。拼接后建筑轮廓出现
重影、错位，说明步骤1的配准有问题。

### 3.2 跟踪（全部文件）+ 视频（逐个文件）

```bash
# 跟踪：一条命令处理 pretrained/ 下所有检测结果，每个 <name>.csv 生成 <name>_tracks.csv
python tracking_pretrained.py --input_dir bin/day2/pretrained
```

跟踪只用CPU，不占GPU：半小时左右的一对数据约1–2分钟，day2 全天66对实测约45分钟。它会
占满多个CPU核，而批量检测的瓶颈正好是CPU解码pcap，所以最好等检测跑完再跟踪；同时跑
不会出错，只是两边都变慢。
已经有 `_tracks.csv` 的文件会自动跳过，所以检测跑到一半时先跟踪一遍、检测全部跑完
再执行同一条命令，就只会补上新完成的那些。改了跟踪参数想全部重跑，加 `--overwrite`。
只想跟踪单个文件，用 `--input bin/day2/pretrained/<name>.csv`，会打印更详细的统计
（每类轨迹数、中位速度等）。

视频一次生成一个文件，挑想看的那一对：

```bash
# 轨迹视频（框 + 轨迹ID + 尾迹 + 速度），输出 <name>_tracks_bev.mp4
python visualize_tracks_bev.py \
  --tracks_csv bin/day2/pretrained/OS-1-128_122211001621_1024x20_20250918_071456946753_tracks.csv \
  --input_h5 bin/day2/pretrained/OS-1-128_122211001621_1024x20_20250918_071456946753.h5

# 检测视频（只有检测框，不含跟踪），输出 <name>_bev.mp4
python visualize_bev.py \
  --input_h5 bin/day2/pretrained/OS-1-128_122211001621_1024x20_20250918_071456946753.h5
```

两个可视化脚本都会**自动找到** `bin/day2/background.npy` 当底图（规则：h5/csv 在
`bin/day2/pretrained/` 下，就去上一级目录 `bin/day2/` 找 `background.npy`），
启动时会打印 `背景底图: .../background.npy (xxxxx 点)`。没找到的话会提示跳过，
这时视频里没有底图。也可以用 `--background <路径>` 手动指定，或用
`--no_background` 关掉底图。

视频配色：**白色背景、灰色底图点云**，深色的框内点，按类别着色的框和尾迹
（红=行人，橙=自行车，绿=小车，蓝=大车，紫=其他）。底图深浅可以用
`--background_color`（默认 `#8c8c8c`）和 `--background_point_size`（默认0.9）调。

---

## 常见问题

**报错 `CUDA error: illegal memory access` / `device-side assert triggered`**
几乎肯定是因为同时跑了不止一个处理进程在抢GPU。用 `nvidia-smi` 看看是不是自己
或者别人还开着另一个任务（配准脚本、批量检测脚本，甚至别的项目的训练任务）。确认
只有一个进程在用GPU之后，检查 `bin/day2/pretrained/` 里是否有异常偏小的 `.h5`
文件（正常几十到几百MB，几KB的是崩溃留下的残留），删掉后重新跑同一条批处理命令
即可（自动跳过已完成的对，只会重跑没跑完的）。

**视频里两台雷达重叠的区域，同一辆车/同一个人变成了一前一后两个框**
几乎都是这一对用的时间偏移不对：两台雷达看到的是不同时刻的同一个目标，位置错开，
融合时匹配不上，就成了两个单雷达框（运动的目标才会错开，停着的不会）。排查步骤：

1. 看这个h5当初用的偏移：
   `python -c "import h5py,hdf5plugin; print(h5py.File('bin/day2/pretrained/<name>.h5','r').attrs['time_offset_us'])"`
2. 和 `bin/day2/offsets/<name>_offset.json` 里的估计值、前后相邻几对的偏移比一比。
   重新跑一遍同一条批处理命令也行：已存在的h5如果和当前该用的偏移差超过50ms，会打印
   `警告: 这个h5用的时间偏移是 ...`，最后汇总列出。
3. 不确定哪个偏移对，就用 `pipeline_pretrained.py --time_offset_us <候选值>` 把这一对
   用几个候选偏移各跑一遍（输出到临时目录），比较CSV里 `num_sensors == 2` 的比例：
   偏移对了，这个比例明显最高（day2 正常是 20–30%），重复框最少。
4. 确定之后，在这一对的 offset json 里加一行 `"override_us": <微秒>`（可再加一行
   `"override_note"` 写明依据），删掉旧的 h5/csv/_tracks.csv/视频，重跑批处理命令。
   有 `override_us` 的对，批处理一律用这个值，`--force_offset` 也不会覆盖它。

day2 实际遇到过：071456946753 这一对的h5是用旧默认值0.9s跑的（应为+0.52s），重叠区
大量车辆被拆成两个，已按上面的步骤修好，旧文件备份在 `bin/day2/_stale_071456_offset0.9s/`。
短pcap对尤其要留意：配对帧不到25帧时自动估计会被判"不可信"改用插值，而插值不一定准
（这一对插值得 +0.224s，正确值是 +0.52s）。

**磁盘空间不够**
一天数据的输出大概是50-60GB。开跑前 `df -h` 确认磁盘够用，跑到一半没盘的话进程
会直接报错退出，之前完成的对不受影响，腾出空间后重跑同一条命令续跑即可。

**处理特别慢，是不是卡住了**
正常情况下console会持续打印每一对处理的进度（帧数/进度条）。如果长时间（几分钟
以上）完全没有任何新输出，才需要怀疑是不是卡死了；正常处理本身就慢（接近1:1
实时），不代表卡住。
