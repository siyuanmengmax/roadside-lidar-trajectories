"""批量流水线：预训练模型检测版

自动扫描pcap文件夹、配对时间重叠的双雷达文件、逐对调用 src/detection/pair_pipeline.py。
pcap 扫描与配对逻辑在 src/utils/pcap_pairs.py（搬自旧流程，选出的文件对与旧流程完全一致）。

模型只加载一次的常驻模式请用 --in_process（默认），逐对起子进程请用 --subprocess。
"""

import os
import sys
import argparse
import subprocess
from datetime import datetime

import numpy as np

from src.utils.pcap_pairs import scan_pcap_folder, find_overlapping_pairs, get_output_filename
from src.utils.layout import fill_paths

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def offset_json_path(one_file, two_file, args):
    stem = get_output_filename(one_file, two_file).replace('.h5', '')
    return os.path.join(args.offset_dir, f"{stem}_offset.json")


def shard_slice(pairs, shard, num_shards):
    """按 pairs[shard::num_shards] 轮转分配。

    pairs 按重叠时刻排序，轮转切片（而非连续切片）能把早晚车流密度的差异摊匀到
    各分片，避免某个分片全是空旷夜间、另一个全是拥堵早高峰。
    """
    return pairs[shard::num_shards]


def estimate_offsets_for(pairs, args):
    """只估计给定这些对的时间偏移，写入 JSON 缓存 —— 不做全局插值。

    各对互不依赖，可以把 pairs 换成任意子集（例如一个分片）来分片并行调用；
    已缓存的对会直接跳过。resolve_offsets() 在此基础上做全量的插值兜底。

    :return: (estimates, pair_time)
        estimates: {name: (offset_us, slope_ppm, ok)}
        pair_time: {name: 录制时刻（epoch秒）}，插值用重叠区中点
    """
    import json
    from src.detection import time_offset as ETO

    os.makedirs(args.offset_dir, exist_ok=True)
    estimates = {}       # name -> (offset_us, slope_ppm, ok)
    pair_time = {}       # name -> 录制时刻（epoch秒），插值用
    detector = None
    parser = ETO.build_parser()

    def _ok(payload):
        """样本太少的话，显著性再高也不可信"""
        return (payload.get('reliable', True)
                and payload.get('paired_frames', 0) >= args.min_paired_frames)

    for i, (one_file, two_file, pair_start, pair_end) in enumerate(pairs, 1):
        name = get_output_filename(one_file, two_file)
        cache = offset_json_path(one_file, two_file, args)
        # 用重叠区中点作时间键：多个 pair 可能共用同一个 target 文件，
        # 拿文件起始时刻会重复，插值退化
        pair_time[name] = (pair_start + (pair_end - pair_start) / 2).timestamp()

        payload = None
        if os.path.exists(cache):
            with open(cache) as f:
                payload = json.load(f)
        if payload and 'override_us' in payload:
            # 人工核实过的偏移（见 NEW_DAY_GUIDE.md 常见问题），优先于自动估计和插值，
            # --force_offset 也不会覆盖它
            estimates[name] = (int(payload['override_us']), 0.0, True)
            print(f"[{i}/{len(pairs)}] {name}: "
                  f"{payload['override_us']/1e6:+.3f}s (人工指定 override_us)")
            continue

        if payload is not None and not args.force_offset:
            if payload.get('mode') == 'failed':
                estimates[name] = (None, 0.0, False)
                print(f"[{i}/{len(pairs)}] {name}: 之前估计失败（缓存），跳过重试 "
                      f"({str(payload.get('error', ''))[:60]})")
            elif payload.get('mode') == 'multiwindow_median':
                estimates[name] = (payload['median_us'], 0.0, True)
                print(f"[{i}/{len(pairs)}] {name}: "
                      f"{payload['median_us']/1e6:+.3f}s (多窗口中位数, 缓存)")
            elif payload.get('mode') == 'linear':
                estimates[name] = (payload['intercept_us'], payload['slope_ppm'], True)
                print(f"[{i}/{len(pairs)}] {name}: "
                      f"{payload['intercept_us']/1e6:+.3f}s {payload['slope_ppm']:+.0f}ppm (缓存)")
            else:
                ok = _ok(payload)
                estimates[name] = (payload['time_offset_us'], 0.0, ok)
                print(f"[{i}/{len(pairs)}] {name}: {payload['time_offset_s']:+.3f}s "
                      f"(缓存){'' if ok else '  [不可信]'}")
            continue

        print(f"\n[{i}/{len(pairs)}] 估计时间偏移: {name}")
        est_args = parser.parse_args([
            '--source_pcap_path', one_file['pcap_path'],
            '--source_json_path', one_file['json_path'],
            '--target_pcap_path', two_file['pcap_path'],
            '--target_json_path', two_file['json_path'],
            '--output', cache,
            '--merge_matrix_path', args.merge_matrix_path,
            '--source_ground_matrix_path', args.source_ground_matrix_path,
            '--target_ground_matrix_path', args.target_ground_matrix_path,
            '--cfg_file', args.cfg_file,
            '--ckpt_path', args.ckpt_path,
            '--openpcdet_root', args.openpcdet_root,
            '--z_sensor_offset', str(args.z_sensor_offset),
            '--score_thresh', str(args.score_thresh),
            '--scan_interval_seconds', str(args.scan_interval_seconds),
            '--time_tolerance_ms', str(args.time_tolerance_ms),
            '--window_seconds', str(args.offset_window_seconds),
        ])
        # 估计窗口不能超过重叠时长，否则会读到重叠区之外去
        overlap = (pair_end - pair_start).total_seconds()
        est_args.window_seconds = max(5.0, min(args.offset_window_seconds, overlap * 0.9))
        if est_args.window_seconds < args.offset_window_seconds:
            print(f"  重叠仅 {overlap:.0f}s，估计窗口收窄到 {est_args.window_seconds:.0f}s")

        try:
            if detector is None:
                from src.detection import PretrainedDetector
                detector = PretrainedDetector(
                    cfg_file=args.cfg_file, ckpt_path=args.ckpt_path,
                    openpcdet_root=args.openpcdet_root,
                    z_sensor_offset=args.z_sensor_offset,
                    score_thresh=args.score_thresh)
            drift = None
            if overlap >= args.drift_min_overlap_seconds:
                # 长文件才值得拟合漂移：短文件里累计漂移小于一个帧周期，常数更稳
                est_args.drift_span_seconds = max(0.0, overlap - est_args.window_seconds)
                drift = ETO.estimate_drift(est_args, detector=detector)

            if drift and drift.get('usable'):
                # 端到端 A/B：线性斜率无收益(-0.3pp)，但多窗口中位数比单窗口(取自
                # 重叠区起点)好 2.6pp。所以默认只取中位数常数，斜率要显式开启。
                if args.enable_drift_slope and drift.get('apply_slope'):
                    estimates[name] = (drift['intercept_us'], drift['slope_ppm'], True)
                    payload = dict(drift); payload['mode'] = 'linear'
                else:
                    estimates[name] = (drift['median_us'], 0.0, True)
                    payload = dict(drift); payload['mode'] = 'multiwindow_median'
            else:
                out = ETO.main(est_args, detector=detector)
                with open(cache) as f:
                    payload = json.load(f)
                estimates[name] = (out['time_offset_us'], 0.0, _ok(payload))
                payload['mode'] = 'constant'
            payload['overlap_seconds'] = overlap
            with open(cache, 'w') as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            print(f"  估计失败({e})")
            estimates[name] = (None, 0.0, False)
            # 失败也要写缓存哨兵：不然分片处理阶段重新 resolve_offsets() 时会对
            # 同一个失败对再打一次GPU（4路并发下就是4倍重复踩坑，实测触发过
            # 一连串 CUDA illegal memory access 的重试风暴）
            try:
                with open(cache, 'w') as f:
                    json.dump({'mode': 'failed', 'error': str(e),
                               'overlap_seconds': overlap}, f, indent=2)
            except Exception:
                pass

    return estimates, pair_time


def resolve_offsets(pairs, args):
    """解析最终时间偏移：先估计（复用缓存），再对不可信的对做插值兜底。

    两台雷达的时间偏移在不同 pcap 对之间并不一致，用同一个全局值会让框级融合大量
    错配 —— 实测某一对用 0.9s 时双雷达一致率 8.3%，用估计出的 0.57s 后升到 21.4%。

    分片处理时，本函数必须传入**全量** pairs 才能算对插值（不可信的对需要看到
    所有可信估计才能按录制时间插值），所以每个处理分片都会把全量 pairs 传进来，
    只是因为缓存已经在 estimate_offsets_for() 阶段热好了，这一步会很快。

    :return: {output_filename: (time_offset_us, slope_ppm)}
    """
    estimates, pair_time = estimate_offsets_for(pairs, args)

    # 不可信的对：按**录制时间插值**，而不是取全局中位数。实测偏移在19分钟内
    # 从 +0.57 单调漂到 -0.61（跨度1.18s），此时中位数回退会错近0.7秒；
    # 相邻时刻的可信估计才是好的先验。
    good = [(pair_time[n], v) for n, (v, _sl, ok) in estimates.items()
            if ok and v is not None]
    good.sort()

    if not good:
        print(f"\n没有可信估计，全部回退到 --time_offset_us {args.time_offset_us} us")
        result = {n: (args.time_offset_us, 0.0) for n in estimates}
        annotate_offset_jsons(pairs, result, {n: 'global_default' for n in estimates}, args)
        return result

    gx = np.array([g[0] for g in good], float)
    gy = np.array([g[1] for g in good], float)
    print(f"\n可信估计 {len(good)}/{len(estimates)} 对，"
          f"跨度 {gy.min()/1e6:+.3f}s ~ {gy.max()/1e6:+.3f}s")
    if len(good) >= 2:
        print("  不可信的对按录制时间在相邻可信估计之间插值")

    result, interpolated = {}, set()
    for name, (v, slope, ok) in estimates.items():
        if ok and v is not None:
            result[name] = (v, slope)
        else:
            # np.interp 在两端自动取最近端点值，正是想要的行为
            est = int(np.interp(pair_time[name], gx, gy))
            print(f"  {name}: 插值得 {est/1e6:+.3f}s")
            result[name] = (est, 0.0)
            interpolated.add(name)
    annotate_offset_jsons(pairs, result, {n: 'interpolated' for n in interpolated}, args)
    return result


# json 里 mode 字段 -> 统一的 method 名
_MODE_TO_METHOD = {'constant': 'single_window', 'multiwindow_median': 'multiwindow_median',
                   'linear': 'linear_drift'}


def annotate_offset_jsons(pairs, result, forced_methods, args):
    """把最终采用的偏移写到每对 offset json 的最前面，让不同估计方式的文件都能用同一个
    字段查：offset_used_us（实际用的偏移）和 method（怎么得来的）。

    method：manual_override（人工 override_us）/ single_window（重叠<300s，单窗口估计）/
    multiwindow_median（重叠≥300s，多窗口取中位数）/ linear_drift（线性漂移，默认不启用）/
    interpolated（自身估计不可信或失败，按录制时间在相邻可信估计间插值）/
    global_default（整批都没有可信估计，用 --time_offset_us）
    """
    import json
    for one_file, two_file, _, _ in pairs:
        name = get_output_filename(one_file, two_file)
        path = offset_json_path(one_file, two_file, args)
        if name not in result or not os.path.exists(path):
            continue
        try:
            with open(path) as f:
                payload = json.load(f)
        except Exception:
            continue
        used_us, slope = result[name]
        if 'override_us' in payload:
            method = 'manual_override'
        else:
            method = forced_methods.get(name) or _MODE_TO_METHOD.get(payload.get('mode'), payload.get('mode'))
        head = {'offset_used_us': int(used_us), 'offset_used_s': round(used_us / 1e6, 6), 'method': method}
        if slope:
            head['offset_used_slope_ppm'] = slope
        rest = {k: v for k, v in payload.items() if k not in
                ('offset_used_us', 'offset_used_s', 'method', 'offset_used_slope_ppm')}
        new = {**head, **rest}
        if new != payload or list(new) != list(payload):
            with open(path, 'w') as f:
                json.dump(new, f, indent=2, ensure_ascii=False)


def build_cli_args(one_file, two_file, output_h5_path, args, offset=None):
    time_offset_us, slope_ppm = offset if offset else (None, 0.0)
    """构造 src/detection/pair_pipeline.py 的命令行参数"""
    return [
        '--source_pcap_path', one_file['pcap_path'],
        '--source_json_path', one_file['json_path'],
        '--target_pcap_path', two_file['pcap_path'],
        '--target_json_path', two_file['json_path'],
        '--output_folder_path', args.output_folder,
        '--output_hdf5_path', output_h5_path,
        '--cache_dir', args.cache_dir,
        '--merge_matrix_path', args.merge_matrix_path,
        '--source_ground_matrix_path', args.source_ground_matrix_path,
        '--target_ground_matrix_path', args.target_ground_matrix_path,
        '--cfg_file', args.cfg_file,
        '--ckpt_path', args.ckpt_path,
        '--openpcdet_root', args.openpcdet_root,
        '--z_sensor_offset', str(args.z_sensor_offset),
        '--score_thresh', str(args.score_thresh),
        '--min_points_in_box', str(args.min_points_in_box),
        '--fusion_iou_thresh', str(args.fusion_iou_thresh),
        '--scan_interval_seconds', str(args.scan_interval_seconds),
        '--time_tolerance_ms', str(args.time_tolerance_ms),
        '--time_offset_us', str(args.time_offset_us if time_offset_us is None
                                else time_offset_us),
        '--time_offset_slope_ppm', str(slope_ppm),
        '--output_hz', str(args.output_hz),
        '--prefetch', str(args.prefetch),
        '--compression', args.compression,
        '--blosc_compressor', args.blosc_compressor,
        '--blosc_clevel', str(args.blosc_clevel),
    ]


OFFSET_MISMATCH_US = 50000   # 一个target帧周期；差得比这还多，说明h5不是用当前偏移跑的


def warn_if_stale(output_h5_path, offset):
    """跳过已存在的h5时，核对它当初用的时间偏移和现在解析出的偏移是否一致。

    曾出现过一个h5是用旧默认值0.9s跑的（早于 --auto_offset），因为文件已存在一直被
    跳过，结果重叠区每辆车都被拆成两个框。返回 True 表示不一致。
    """
    if not offset:
        return False
    try:
        import h5py
        import hdf5plugin  # noqa: F401
        with h5py.File(output_h5_path, 'r') as f:
            used = int(f.attrs['time_offset_us'])
    except Exception:
        return False
    want = int(offset[0])
    if abs(used - want) <= OFFSET_MISMATCH_US:
        return False
    print(f"  警告: 这个h5用的时间偏移是 {used/1e6:+.3f}s，当前应为 {want/1e6:+.3f}s。"
          f"删掉它重跑（或加 --force）才会用新偏移")
    return True


def report_stale(stale):
    if stale:
        print(f"\n注意: {len(stale)} 个已存在的h5与当前时间偏移不一致（见上面的警告）:")
        for n in stale:
            print(f"  {n}")


def run_in_process(pairs, args, offsets=None):
    """在当前进程里跑完所有文件对 —— 模型只加载一次，省掉每对约20秒的初始化。"""
    from src.detection import pair_pipeline

    parser = pair_pipeline.build_parser()
    success = failed = skipped = 0
    stale = []

    for i, (one_file, two_file, _, _) in enumerate(pairs, 1):
        output_filename = get_output_filename(one_file, two_file)
        output_h5_path = os.path.join(args.output_folder, output_filename)

        if os.path.exists(output_h5_path) and not args.force:
            print(f"\n[{i}/{len(pairs)}] 跳过（已存在）: {output_filename}")
            skipped += 1
            if warn_if_stale(output_h5_path, (offsets or {}).get(output_filename)):
                stale.append(output_filename)
            continue

        print(f"\n{'='*70}")
        print(f"[{i}/{len(pairs)}] {output_filename}")
        print(f"  Source: {one_file['filename']}")
        print(f"  Target: {two_file['filename']}")
        print(f"{'='*70}")

        if args.dry_run:
            print("  [DRY RUN] 跳过实际处理")
            continue

        pair_args = parser.parse_args(build_cli_args(
            one_file, two_file, output_h5_path, args,
            (offsets or {}).get(output_filename)))
        try:
            pair_pipeline.main(pair_args)
            success += 1
        except Exception as e:
            import traceback
            print(f"  处理失败: {e}")
            traceback.print_exc()
            failed += 1

    report_stale(stale)
    return success, failed, skipped


def run_subprocess(pairs, args, offsets=None):
    """逐对起独立子进程 —— 慢一些，但单对崩溃不会影响整批。"""
    success = failed = skipped = 0
    stale = []

    for i, (one_file, two_file, _, _) in enumerate(pairs, 1):
        output_filename = get_output_filename(one_file, two_file)
        output_h5_path = os.path.join(args.output_folder, output_filename)

        if os.path.exists(output_h5_path) and not args.force:
            print(f"\n[{i}/{len(pairs)}] 跳过（已存在）: {output_filename}")
            skipped += 1
            if warn_if_stale(output_h5_path, (offsets or {}).get(output_filename)):
                stale.append(output_filename)
            continue

        print(f"\n{'='*70}")
        print(f"[{i}/{len(pairs)}] {output_filename}")
        print(f"{'='*70}")

        if args.dry_run:
            print("  [DRY RUN] 跳过实际处理")
            continue

        cmd = [sys.executable, '-m', 'src.detection.pair_pipeline'] + \
              build_cli_args(one_file, two_file, output_h5_path, args,
                             (offsets or {}).get(output_filename))
        # 用 -m 运行需要能找到 src 包；工作目录不变（命令里的相对路径照常解析）
        env = dict(os.environ)
        env['PYTHONPATH'] = REPO_ROOT + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
        try:
            subprocess.run(cmd, check=True, env=env)
            success += 1
        except subprocess.CalledProcessError as e:
            print(f"  处理失败: {e}")
            failed += 1

    report_stale(stale)
    return success, failed, skipped


def discover_pairs(args):
    """扫描双雷达文件夹、配对、按 --limit 截断，并打印摘要。不做确认交互。"""
    print(f"\n扫描 Source 文件夹: {args.source_folder}")
    one_files = scan_pcap_folder(args.source_folder)
    print(f"  找到 {len(one_files)} 个 pcap 文件")

    print(f"\n扫描 Target 文件夹: {args.target_folder}")
    two_files = scan_pcap_folder(args.target_folder)
    print(f"  找到 {len(two_files)} 个 pcap 文件")

    if not one_files or not two_files:
        print("\n错误: 没有找到足够的pcap文件")
        return []

    print("\n查找有时间重叠的文件对...")
    pairs = find_overlapping_pairs(one_files, two_files)
    print(f"找到 {len(pairs)} 对有重叠的文件")

    if not pairs:
        print("\n没有找到任何有时间重叠的文件对！")
        return []

    if args.limit:
        pairs = pairs[:args.limit]
        print(f"按 --limit 只处理前 {len(pairs)} 对")

    total_overlap_sec = 0
    print(f"\n{'='*70}")
    print("将要处理的文件对:")
    print(f"{'='*70}")
    for i, (one_file, two_file, start, end) in enumerate(pairs, 1):
        duration = (end - start).total_seconds()
        total_overlap_sec += duration
        print(f"[{i}] {get_output_filename(one_file, two_file)}  重叠 {duration:.1f}秒")

    print(f"\n总计: {len(pairs)} 对, 总重叠 {total_overlap_sec/60:.1f} 分钟")
    print(f"预计输出帧数: 约 {total_overlap_sec * args.output_hz:.0f} 帧")
    return pairs


def _child_argv(args, shard, num_shards, estimate_only):
    """把当前 args 重新序列化成命令行参数，用于派生分片子进程。

    直接遍历 vars(args) 通用重建，而不是逐个列出参数名，这样新增 CLI 参数时
    不用记得在这里同步维护。
    """
    overrides = {'shard': shard, 'num_shards': num_shards,
                 'estimate_only': estimate_only, 'workers': 0, 'yes': True}
    argv = []
    for key, val in vars(args).items():
        if key in overrides:
            val = overrides[key]
        if isinstance(val, bool):
            if val:
                argv.append(f'--{key}')
            continue
        if val is None:
            continue
        argv.append(f'--{key}')
        argv.append(str(val))
    return argv


def _run_children(args, estimate_only):
    """派生 args.workers 个子进程各跑一个分片，等待全部结束。"""
    procs = [
        subprocess.Popen([sys.executable, os.path.abspath(__file__)] +
                          _child_argv(args, shard=i, num_shards=args.workers,
                                      estimate_only=estimate_only))
        for i in range(args.workers)
    ]
    codes = [p.wait() for p in procs]
    bad = [i for i, c in enumerate(codes) if c != 0]
    if bad:
        print(f"\n警告: 分片 {bad} 子进程异常退出 (exit codes: {[codes[i] for i in bad]})")
    return len(bad) == 0


def run_workers(args):
    """父进程编排模式：先N路并行估计偏移，再N路并发处理。

    单个 pipeline 实例在 RTX 4090 上约占24%GPU（32.5ms前向/134ms墙钟），几路
    并发刚好能吃满GPU；每一路都是独立 python 子进程，天然避免 CUDA 多进程共享
    上下文的麻烦。偏移插值的回退必须看到全部对，所以必须先等估计阶段全部完成、
    缓存写盘之后，处理阶段的每个分片才能各自安全地只 resolve 自己需要的偏移。
    """
    print(f"\n{'='*70}")
    print(f"批量流水线：预训练模型检测（晚融合） —— {args.workers} 路分片并发")
    print(f"{'='*70}")

    pairs = discover_pairs(args)
    if not pairs:
        return

    if args.dry_run:
        print("\n[DRY RUN] --workers 仅预览，不派生子进程")
        return

    if not args.yes:
        if input(f"\n确认用 {args.workers} 路并发处理这 {len(pairs)} 对文件? [y/N]: ").lower() != 'y':
            print("已取消")
            return

    os.makedirs(args.output_folder, exist_ok=True)

    if args.auto_offset:
        print(f"\n{'='*70}")
        print(f"阶段 1/2: {args.workers} 路并行估计时间偏移")
        print(f"{'='*70}")
        _run_children(args, estimate_only=True)

    print(f"\n{'='*70}")
    print(f"阶段 2/2: {args.workers} 路并发处理")
    print(f"{'='*70}")
    start_time = datetime.now()
    _run_children(args, estimate_only=False)
    duration = (datetime.now() - start_time).total_seconds()

    print(f"\n{'='*70}")
    print("全部分片完成!")
    print(f"{'='*70}")
    print(f"  总耗时（处理阶段）: {duration:.1f}秒 ({duration/60:.1f}分钟)")
    print(f"  输出目录: {args.output_folder}")
    print(f"{'='*70}\n")


DAY_PATH_ARGS = {
    'source_folder': 'source_folder', 'target_folder': 'target_folder',
    'output_folder': 'detections_dir', 'cache_dir': 'cache_dir', 'offset_dir': 'offset_dir',
    'merge_matrix_path': 'merge_matrix_path',
    'source_ground_matrix_path': 'source_ground_matrix_path',
    'target_ground_matrix_path': 'target_ground_matrix_path',
}
LEGACY_DEFAULTS = {
    'source_folder': 'raw/source', 'target_folder': 'raw/target',
    'output_folder': 'output/detections', 'cache_dir': 'output/ts_cache',
    'offset_dir': 'output/offsets', 'merge_matrix_path': 'output/merge_matrix.npy',
    'source_ground_matrix_path': 'output/source_ground_matrix.npy',
    'target_ground_matrix_path': 'output/target_ground_matrix.npy',
}


def main(args):
    fill_paths(args, DAY_PATH_ARGS, LEGACY_DEFAULTS)
    if not args.dry_run:
        # 启动时就确定 OpenPCDet 路径，找不到立刻报错，而不是跑到加载模型时才失败；
        # 解析后的绝对路径会原样传给子进程
        from src.detection import resolve_openpcdet_root
        args.openpcdet_root = resolve_openpcdet_root(args.openpcdet_root)
    if not (0 <= args.shard < args.num_shards):
        raise ValueError(f"--shard 必须在 [0, --num_shards) 内，"
                          f"现在是 shard={args.shard} num_shards={args.num_shards}")

    if args.workers and args.workers > 1:
        return run_workers(args)

    print(f"\n{'='*70}")
    print("批量流水线：预训练模型检测（晚融合）")
    print(f"{'='*70}")

    pairs = discover_pairs(args)
    if not pairs:
        return

    if args.estimate_only:
        if not args.auto_offset:
            print("\n--estimate_only 需要同时指定 --auto_offset，否则无事可做")
            return
        shard_pairs = shard_slice(pairs, args.shard, args.num_shards)
        print(f"\n{'='*70}")
        print(f"仅估计时间偏移: 分片 {args.shard}/{args.num_shards}，"
              f"{len(shard_pairs)}/{len(pairs)} 对")
        print(f"{'='*70}")
        estimate_offsets_for(shard_pairs, args)
        print("\n本分片估计完成")
        return

    if not args.yes and not args.dry_run:
        if input(f"\n确认处理这 {len(pairs)} 对文件? [y/N]: ").lower() != 'y':
            print("已取消")
            return

    os.makedirs(args.output_folder, exist_ok=True)

    offsets = None
    if args.auto_offset and args.dry_run:
        print("\n[DRY RUN] 跳过时间偏移估计")
    elif args.auto_offset:
        print(f"\n{'='*70}")
        print("逐对估计双雷达时间偏移")
        print(f"{'='*70}")
        offsets = resolve_offsets(pairs, args)
        n_lin = sum(1 for _v, sl in offsets.values() if sl)
        print(f"\n估计完成: {len(offsets)} 对，其中 {n_lin} 对启用线性漂移补偿")
        for k, (v, sl) in sorted(offsets.items()):
            print(f"  {k[:50]:<50} {v/1e6:+.3f}s" + (f"  {sl:+.0f}ppm" if sl else ""))
    else:
        print(f"\n使用全局固定偏移 {args.time_offset_us} us "
              f"（不同 pcap 对的偏移其实不一致，建议加 --auto_offset）")

    shard_pairs = pairs
    if args.num_shards > 1:
        shard_pairs = shard_slice(pairs, args.shard, args.num_shards)
        print(f"\n分片 {args.shard}/{args.num_shards}: 本分片处理 "
              f"{len(shard_pairs)}/{len(pairs)} 对")

    start_time = datetime.now()
    runner = run_subprocess if args.subprocess else run_in_process
    success, failed, skipped = runner(shard_pairs, args, offsets)
    duration = (datetime.now() - start_time).total_seconds()

    print(f"\n{'='*70}")
    print("批量处理完成!")
    print(f"{'='*70}")
    total_desc = (f"{len(shard_pairs)} (全量 {len(pairs)})"
                  if args.num_shards > 1 else str(len(shard_pairs)))
    print(f"  总文件对数: {total_desc}")
    print(f"  成功: {success}   跳过: {skipped}   失败: {failed}")
    print(f"  总耗时: {duration:.1f}秒 ({duration/60:.1f}分钟)")
    print(f"  输出目录: {args.output_folder}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量预训练模型检测")

    parser.add_argument("--day", default=None,
                        help="录制日期，如 2025-09-18。按目录约定推出下面所有路径"
                             "（raw/<日期>/、output/<日期>/...），单独给的路径参数优先")
    parser.add_argument("--source_folder", default=None)
    parser.add_argument("--target_folder", default=None)
    parser.add_argument("--output_folder", default=None, help="检测结果目录")
    parser.add_argument("--cache_dir", default=None)

    parser.add_argument("--merge_matrix_path", default=None)
    parser.add_argument("--source_ground_matrix_path", default=None)
    parser.add_argument("--target_ground_matrix_path", default=None)

    parser.add_argument("--cfg_file", default="cfgs/nuscenes_models/cbgs_voxel0075_voxelnext.yaml")
    parser.add_argument("--ckpt_path", default="checkpoints/cbgs_voxel0075_voxelnext_nds6665.pth")
    parser.add_argument("--openpcdet_root", default=None,
                        help="OpenPCDet 仓库根目录；不传时读环境变量 OPENPCDET_ROOT")
    parser.add_argument("--z_sensor_offset", type=float, default=1.84)
    parser.add_argument("--score_thresh", type=float, default=0.45)
    parser.add_argument("--min_points_in_box", type=int, default=-1,
                        help="-1=按类别阈值（行人/两轮车5，车辆20），正整数=统一阈值")
    parser.add_argument("--fusion_iou_thresh", type=float, default=0.3)

    parser.add_argument("--scan_interval_seconds", type=float, default=0.05)
    parser.add_argument("--time_tolerance_ms", type=float, default=25)
    parser.add_argument("--time_offset_us", type=int, default=900000)
    parser.add_argument("--output_hz", type=float, default=10)
    parser.add_argument("--prefetch", type=int, default=3,
                        help="后台预取队列长度，0=关闭")

    parser.add_argument("--compression", default='blosc',
                        choices=['blosc', 'gzip', 'lzf', 'none'])
    parser.add_argument("--blosc_compressor", default='zstd',
                        choices=['zstd', 'lz4', 'blosclz'])
    parser.add_argument("--blosc_clevel", type=int, default=5)

    parser.add_argument("--auto_offset", action='store_true',
                        help="逐对自动估计双雷达时间偏移（强烈建议开启）。"
                             "结果缓存在 --offset_dir，重跑直接复用")
    parser.add_argument("--offset_dir", default=None)
    parser.add_argument("--offset_window_seconds", type=float, default=25,
                        help="每对用于估计偏移的时间窗长度")
    parser.add_argument("--drift_min_overlap_seconds", type=float, default=300,
                        help="重叠超过该时长就用多窗口估计取中位数作常数偏移；"
                             "更短的用单窗口估计")
    parser.add_argument("--enable_drift_slope", action='store_true',
                        help="启用线性漂移补偿。端到端A/B显示相对最佳常数无收益"
                             "(-0.3pp)，故默认关闭，保留开关备查")
    parser.add_argument("--min_paired_frames", type=int, default=25,
                        help="估计时配对帧数低于该值就判为样本不足、不可信")
    parser.add_argument("--force_offset", action='store_true',
                        help="忽略已缓存的偏移，重新估计")

    parser.add_argument("--subprocess", action='store_true',
                        help="每对起独立子进程（更隔离但每对多约20秒模型加载）")

    parser.add_argument("--workers", type=int, default=0,
                        help="并发路数：父进程派生N个分片子进程，先N路并行估计偏移"
                             "(阶段1)、再N路并发处理(阶段2)。0=不启用，单进程直接跑。"
                             "单实例约占1/4 GPU，几路并发就能吃满")
    parser.add_argument("--shard", type=int, default=0,
                        help="本进程处理第几个分片(0-indexed)。--workers会自动派生，"
                             "手动分开跑（例如分到多台机器）时才需要自己指定")
    parser.add_argument("--num_shards", type=int, default=1,
                        help="分片总数，pairs按 pairs[shard::num_shards] 轮转分配")
    parser.add_argument("--estimate_only", action='store_true',
                        help="只做本分片的时间偏移估计并写入缓存，不跑检测/融合/跟踪。"
                             "各对互不依赖可放心分片并行；--workers会自动调用这一阶段")

    parser.add_argument("--limit", type=int, default=None, help="只处理前N对，用于试跑")
    parser.add_argument("--dry_run", action='store_true')
    parser.add_argument("--force", action='store_true')
    parser.add_argument("--yes", "-y", action='store_true')

    main(parser.parse_args())
