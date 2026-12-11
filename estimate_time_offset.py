"""自动估计双雷达之间的时间偏移

原先 --time_offset_us 是一个全局固定值，靠人工观察拼接点云是否合理来定。但不同
pcap 对之间偏移并不一致，需要逐对估计。

思路：正确的偏移应该让两台雷达检出的框重合得最多。所以
  1. 两个 pcap 各自独立解码 + 推理**一次**，缓存"带时间戳的框"（世界系）
  2. 对每个候选偏移，只做纯框匹配打分（微秒级），扫几百个候选也很快

静态目标在任何偏移下都重合，会把曲线压平但不影响峰值位置；因此额外单独统计
"运动目标"的匹配数作为更锐利的判据。
"""

import os
import re
import json
import argparse
from datetime import datetime, timedelta

import numpy as np
from tqdm import tqdm
from ouster.sdk import client, pcap

from src.utils.io import transform_pcd
from src.detection.pretrained import PretrainedDetector, transform_boxes, bev_iou, resolve_openpcdet_root
from src.utils.pcap_reader import parse_pcap_filename

INPUT_COLUMNS = ['x', 'y', 'z', 'range', 'reflectivity', 'near_ir']


def iter_pcap_frames(pcap_path, json_path, stride, max_frames, skip_frames=0):
    """单个 pcap 的帧迭代器，产出 (点云数组, 绝对时间)。

    时间的算法与 DualLidarPcapReader 一致：文件名里的起始时间 + 扫描时间戳相对第一帧
    的增量。这样两台雷达的时间才在同一个基准上。
    """
    start_time = parse_pcap_filename(pcap_path)

    with open(json_path, 'r') as f:
        metadata = client.SensorInfo(f.read())

    source = pcap.PcapMultiPacketReader(pcap_path, metadatas=[metadata])
    xyzlut = client.XYZLut(metadata)
    scans = client.ScansMulti(source).single_source(0)

    first_ts = None
    emitted = 0

    for i, scan in enumerate(scans):
        ts_ns = scan.timestamp[0]
        if first_ts is None:
            first_ts = ts_ns
        t = start_time + timedelta(seconds=(ts_ns - first_ts) / 1e9)

        if i < skip_frames or (i - skip_frames) % stride != 0:
            continue

        xyz = xyzlut(scan.field(client.ChanField.RANGE)).reshape(-1, 3)
        ranges = scan.field(client.ChanField.RANGE).astype(np.float32).flatten() / 1000.0
        refl = scan.field(client.ChanField.REFLECTIVITY).astype(np.float32).flatten()
        near_ir = scan.field(client.ChanField.NEAR_IR).astype(np.float32).flatten()

        arr = np.column_stack([xyz, ranges, refl, near_ir])
        arr = arr[~np.isnan(xyz).any(axis=1)]

        yield arr, t

        emitted += 1
        if max_frames and emitted >= max_frames:
            return


def collect_boxes(pcap_path, json_path, ground_matrix, to_world, detector,
                  stride, max_frames, skip_frames, desc):
    """解码 + 推理一整段，返回每帧的世界系检测框"""
    frames = []
    it = iter_pcap_frames(pcap_path, json_path, stride, max_frames, skip_frames)

    for arr, t in tqdm(it, total=max_frames, desc=desc):
        ground = transform_pcd(arr, ground_matrix)
        pts, _ = detector.prepare_cloud(ground, INPUT_COLUMNS)
        det = detector.infer([pts])[0]

        frames.append({
            'time': t.timestamp(),
            'boxes': transform_boxes(det['boxes'], to_world),
            'labels': det['project_labels'],
        })
    return frames


def mark_moving(frames, thresh=0.5):
    """标记每帧里的运动目标：同一台雷达上，上一采样帧附近没有同类框的即判为在动。

    静态目标在任何偏移下都能匹配上，会把打分曲线压平；只看运动目标峰值更锐利。
    """
    for k, f in enumerate(frames):
        moving = np.ones(len(f['boxes']), bool)
        if k > 0:
            prev = frames[k - 1]
            for i, b in enumerate(f['boxes']):
                for j, pb in enumerate(prev['boxes']):
                    if prev['labels'][j] != f['labels'][i]:
                        continue
                    if np.hypot(b[0] - pb[0], b[1] - pb[1]) < thresh:
                        moving[i] = False
                        break
        f['moving'] = moving
    return frames


def score_offset(src_frames, tgt_times, tgt_frames, offset, tol, iou_thresh):
    """给定偏移的打分：(全部匹配数, 运动目标匹配数, 配对帧数)

    偏移的物理含义与 pipeline 一致：给 target 的时间戳加上 offset 后再与 source 对齐。
    """
    total = moving = paired = 0

    for f in src_frames:
        # target 时间加上 offset 后，找与该 source 帧最近的一帧
        idx = np.searchsorted(tgt_times + offset, f['time'])
        best, best_dt = -1, tol + 1
        for cand in (idx - 1, idx):
            if 0 <= cand < len(tgt_times):
                dt = abs(tgt_times[cand] + offset - f['time'])
                if dt < best_dt:
                    best, best_dt = cand, dt
        if best < 0 or best_dt > tol:
            continue

        paired += 1
        g = tgt_frames[best]
        used = set()
        for i, b in enumerate(f['boxes']):
            for j, tb in enumerate(g['boxes']):
                if j in used or g['labels'][j] != f['labels'][i]:
                    continue
                if bev_iou(b, tb) >= iou_thresh:
                    used.add(j)
                    total += 1
                    if f['moving'][i] and g['moving'][j]:
                        moving += 1
                    break

    return total, moving, paired


def main(args, detector=None):
    """传入 detector 可跨多对复用，省掉每对约20秒的模型加载。"""
    matrices = {
        'source_ground': np.load(args.source_ground_matrix_path),
        'target_ground': np.load(args.target_ground_matrix_path),
        'merge': np.load(args.merge_matrix_path),
    }

    src_start = parse_pcap_filename(args.source_pcap_path)
    tgt_start = parse_pcap_filename(args.target_pcap_path)
    print(f"Source 起始: {src_start}")
    print(f"Target 起始: {tgt_start}")

    # 两个 pcap 起始时间不同，把晚开始的那个对齐过去，保证采样落在重叠区
    lead = (tgt_start - src_start).total_seconds()
    input_hz = 1.0 / args.scan_interval_seconds
    src_skip = int((max(0.0, lead) + args.window_start_seconds) * input_hz)
    tgt_skip = int((max(0.0, -lead) + args.window_start_seconds) * input_hz)
    print(f"起始差 {lead:+.2f}s -> source 跳过 {src_skip} 帧, target 跳过 {tgt_skip} 帧")

    if detector is None:
        detector = PretrainedDetector(
            cfg_file=args.cfg_file,
            ckpt_path=args.ckpt_path,
            openpcdet_root=args.openpcdet_root,
            z_sensor_offset=args.z_sensor_offset,
            score_thresh=args.score_thresh,
        )

    n_src = int(args.window_seconds * input_hz / args.source_stride)
    n_tgt = int(args.window_seconds * input_hz / args.target_stride)

    # source 稀疏采样即可；target 采密一些，偏移的分辨率取决于 target 的帧间隔
    src_frames = collect_boxes(
        args.source_pcap_path, args.source_json_path,
        matrices['source_ground'], matrices['merge'], detector,
        args.source_stride, n_src, src_skip, "Source 推理")
    tgt_frames = collect_boxes(
        args.target_pcap_path, args.target_json_path,
        matrices['target_ground'], np.eye(4), detector,
        args.target_stride, n_tgt, tgt_skip, "Target 推理")

    src_frames = mark_moving(src_frames)
    tgt_frames = mark_moving(tgt_frames)

    n_src_box = sum(len(f['boxes']) for f in src_frames)
    n_tgt_box = sum(len(f['boxes']) for f in tgt_frames)
    n_src_mov = sum(int(f['moving'].sum()) for f in src_frames)
    n_tgt_mov = sum(int(f['moving'].sum()) for f in tgt_frames)
    print(f"\nSource: {len(src_frames)} 帧 / {n_src_box} 框（运动 {n_src_mov}）")
    print(f"Target: {len(tgt_frames)} 帧 / {n_tgt_box} 框（运动 {n_tgt_mov}）")

    if n_src_mov < 20 or n_tgt_mov < 20:
        print("\n警告: 运动目标太少，该时段可能没有车流，估计结果不可靠。"
              "建议换一个 --window_start_seconds 或加大 --window_seconds")

    tgt_times = np.array([f['time'] for f in tgt_frames])
    tol = args.time_tolerance_ms / 1000.0

    offsets = np.arange(args.search_min, args.search_max + 1e-9, args.search_step)
    print(f"\n搜索 {len(offsets)} 个候选偏移: "
          f"[{args.search_min:+.2f}, {args.search_max:+.2f}]s 步长 {args.search_step*1000:.0f}ms")

    curve = []
    for off in tqdm(offsets, desc="扫描偏移"):
        curve.append(score_offset(src_frames, tgt_times, tgt_frames, off, tol, args.iou_thresh))
    curve = np.array(curve)          # (N, 3): total, moving, paired

    total, moving, paired = curve[:, 0], curve[:, 1], curve[:, 2]
    # 用运动目标的匹配数做主判据；没有运动目标时退回总匹配数
    primary = moving if moving.max() >= args.min_moving_matches else total

    # 打分曲线是 target 帧间隔宽的阶梯（偏移在同一帧间隔内不改变配对结果），
    # 所以取最高平台的中心而不是左边界，误差能少半个帧周期
    peak_mask = primary == primary.max()
    # 只取包含 argmax 的那一段连续平台，避免多个等高平台被混在一起
    lo = hi = int(np.argmax(primary))
    while lo - 1 >= 0 and peak_mask[lo - 1]:
        lo -= 1
    while hi + 1 < len(primary) and peak_mask[hi + 1]:
        hi += 1
    best_i = (lo + hi) // 2
    best_offset = float((offsets[lo] + offsets[hi]) / 2)

    # 峰值显著性：峰值相对于其余位置的中位数
    others = np.delete(primary, best_i)
    baseline = float(np.median(others)) if len(others) else 0.0
    peak = float(primary[best_i])
    sharpness = (peak - baseline) / peak if peak > 0 else 0.0

    print(f"\n{'='*70}")
    print("估计结果")
    print(f"{'='*70}")
    print(f"最佳偏移: {best_offset:+.3f} s  ({int(round(best_offset*1e6))} us)")
    print(f"  最高平台 [{offsets[lo]:+.3f}, {offsets[hi]:+.3f}]s，取中心；"
          f"分辨率下限约 {1000*args.scan_interval_seconds*args.target_stride:.0f}ms")
    print(f"  判据: {'运动目标匹配' if primary is moving else '全部匹配'}")
    print(f"  峰值 {peak:.0f}  基线中位数 {baseline:.0f}  显著性 {sharpness:.2f}")
    print(f"  该偏移下配对帧数 {paired[best_i]:.0f} / {len(src_frames)}, "
          f"总匹配 {total[best_i]:.0f}")

    if sharpness < args.min_sharpness:
        print(f"\n  ⚠ 显著性低于 {args.min_sharpness}，峰值不明确 —— "
              f"该时段可能车流太少，结果不可信，建议人工复核")

    print("\n附近的打分（运动/全部）:")
    for d in range(max(0, best_i - 5), min(len(offsets), best_i + 6)):
        mark = " <<<" if d == best_i else ""
        print(f"  {offsets[d]:+.3f}s   {moving[d]:5.0f} / {total[d]:5.0f}{mark}")
    print(f"{'='*70}\n")

    if args.output:
        payload = {
            'source_pcap': os.path.basename(args.source_pcap_path),
            'target_pcap': os.path.basename(args.target_pcap_path),
            'time_offset_us': int(round(best_offset * 1e6)),
            'time_offset_s': best_offset,
            'sharpness': sharpness,
            'peak': peak,
            'baseline': baseline,
            'paired_frames': int(paired[best_i]),
            'reliable': bool(sharpness >= args.min_sharpness),
            'curve': {'offsets': offsets.tolist(),
                      'moving': moving.tolist(),
                      'total': total.tolist()},
        }
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(payload, f, indent=2)
        print(f"结果已写入: {args.output}")

    return {'time_offset_us': int(round(best_offset * 1e6)),
            'time_offset_s': best_offset,
            'sharpness': sharpness,
            'reliable': bool(sharpness >= args.min_sharpness)}


def estimate_drift(args, detector=None, starts=None):
    """多窗口估计 + 线性拟合，得到随时间变化的偏移。

    两台雷达都是 timestamp_mode=TIME_FROM_INTERNAL_OSC（各自的自由振荡器，无 PTP/PPS
    同步），所以相对时钟频率必然有差，偏移在单个文件内会漂移。实测某 26 分钟文件内
    偏移跨度 290ms（约6个帧周期），按 12m/s 算首尾空间错位差 3.5m。

    返回的模型以 **target pcap 的起始时刻** 为时间原点：
        offset(t) = intercept_us + slope_ppm * (t - target_pcap_start)   [微秒]
    （ppm 与 us/s 同量纲，所以 slope 直接就是 us/s）

    :return: dict，含 intercept_us / slope_ppm / r2 / windows / usable
    """
    if starts is None:
        starts = list(np.linspace(0, max(0.0, args.drift_span_seconds), args.drift_windows))

    lead = (parse_pcap_filename(args.target_pcap_path)
            - parse_pcap_filename(args.source_pcap_path)).total_seconds()
    base_skip = max(0.0, -lead)

    samples = []
    for st in starts:
        sub = argparse.Namespace(**vars(args))
        sub.window_start_seconds = float(st)
        sub.output = None
        print(f"\n----- 漂移采样: window_start = {st:.0f}s -----")
        try:
            r = main(sub, detector=detector)
        except Exception as e:
            print(f"  失败: {e}")
            continue
        if not r['reliable']:
            print("  显著性不足，该窗口不计入拟合")
            continue
        # 该窗口中心相对 target pcap 起始时刻的秒数
        t_center = base_skip + st + args.window_seconds / 2.0
        samples.append((t_center, r['time_offset_s'], r['sharpness']))

    if len(samples) < args.drift_min_windows:
        print(f"\n可用窗口 {len(samples)} < {args.drift_min_windows}，不足以拟合漂移")
        return {'usable': False, 'windows': len(samples)}

    x = np.array([s[0] for s in samples])
    y = np.array([s[1] for s in samples])
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else 0.0
    span = abs(slope) * (x.max() - x.min())

    print(f"\n{'='*70}")
    print("漂移拟合")
    print(f"{'='*70}")
    for t, off, sh in samples:
        print(f"  t={t:7.1f}s   offset={off:+.3f}s   显著性 {sh:.2f}")
    print(f"\n  slope = {slope*1e6:+.1f} ppm ({slope*1e6:+.1f} us/s)")
    print(f"  intercept(t=0) = {intercept:+.3f} s")
    print(f"  R² = {r2:.2f}   残差 std = {resid.std()*1000:.0f} ms")
    print(f"  跨 {x.max()-x.min():.0f}s 累计漂移 = {span*1000:.0f} ms")

    # 漂移小于一个帧周期就没必要做时变补偿，常数更稳
    quant = args.scan_interval_seconds * args.target_stride
    worth_it = span > quant
    if not worth_it:
        print(f"  → 累计漂移小于一个帧周期({quant*1000:.0f}ms)，用常数偏移即可")
    print(f"{'='*70}\n")

    # 端到端 A/B 实测：线性补偿相对最佳常数没有收益（-0.3pp），但常数取自
    # 重叠区起点 vs 取自多窗口中位数差了 2.6pp。所以多窗口的价值在于给出一个
    # 稳健的常数，而不是斜率。默认不启用斜率。
    median_us = int(round(float(np.median(y)) * 1e6))
    print(f"  多窗口中位数 = {median_us/1e6:+.3f}s  ← 默认用它作常数偏移")

    return {
        'usable': True,
        'median_us': median_us,
        'apply_slope': bool(worth_it),
        'intercept_us': int(round(intercept * 1e6)),
        'slope_ppm': float(slope * 1e6),
        'r2': float(r2),
        'residual_ms': float(resid.std() * 1000),
        'drift_ms': float(span * 1000),
        'windows': len(samples),
        'samples': [[float(t), float(o), float(s)] for t, o, s in samples],
    }


def build_parser():
    p = argparse.ArgumentParser(description="自动估计双雷达时间偏移")
    p.add_argument("--source_pcap_path", required=True)
    p.add_argument("--source_json_path", required=True)
    p.add_argument("--target_pcap_path", required=True)
    p.add_argument("--target_json_path", required=True)
    p.add_argument("--output", default=None, help="结果JSON路径")

    p.add_argument("--merge_matrix_path", default="output/merge_matrix.npy")
    p.add_argument("--source_ground_matrix_path", default="output/source_ground_matrix.npy")
    p.add_argument("--target_ground_matrix_path", default="output/target_ground_matrix.npy")

    p.add_argument("--cfg_file", default="cfgs/nuscenes_models/cbgs_voxel0075_voxelnext.yaml")
    p.add_argument("--ckpt_path", default="checkpoints/cbgs_voxel0075_voxelnext_nds6665.pth")
    p.add_argument("--openpcdet_root", default=None,
                   help="OpenPCDet 仓库根目录；不传时读环境变量 OPENPCDET_ROOT")
    p.add_argument("--z_sensor_offset", type=float, default=1.84)
    p.add_argument("--score_thresh", type=float, default=0.45)

    p.add_argument("--scan_interval_seconds", type=float, default=0.05)
    p.add_argument("--window_seconds", type=float, default=25,
                   help="用于估计的时间窗长度")
    p.add_argument("--window_start_seconds", type=float, default=0,
                   help="从重叠区起点再往后多少秒开始取窗。用于分段检验偏移是否随时间漂移")
    p.add_argument("--source_stride", type=int, default=4,
                   help="source 采样间隔（帧）。稀疏即可")
    p.add_argument("--target_stride", type=int, default=1,
                   help="target 采样间隔（帧）。偏移分辨率取决于它，建议保持1")
    p.add_argument("--time_tolerance_ms", type=float, default=25)

    p.add_argument("--search_min", type=float, default=-2.0)
    p.add_argument("--search_max", type=float, default=2.0)
    p.add_argument("--search_step", type=float, default=0.01)
    p.add_argument("--iou_thresh", type=float, default=0.3)
    p.add_argument("--min_moving_matches", type=int, default=20,
                   help="运动目标匹配数达到该值才用它做主判据")
    p.add_argument("--drift_windows", type=int, default=5,
                   help="漂移估计用几个窗口")
    p.add_argument("--drift_span_seconds", type=float, default=1200,
                   help="漂移采样铺开的时间跨度，会被重叠时长截断")
    p.add_argument("--drift_min_windows", type=int, default=4,
                   help="可用窗口少于该值就放弃拟合漂移、退回常数偏移")
    p.add_argument("--min_sharpness", type=float, default=0.35,
                   help="峰值显著性低于该值就提示结果不可信")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.openpcdet_root = resolve_openpcdet_root(args.openpcdet_root)
    main(args)
