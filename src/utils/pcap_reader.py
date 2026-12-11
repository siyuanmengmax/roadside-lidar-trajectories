"""双雷达 pcap 读取：按文件名解析起始时间，两遍扫描（先收时间戳、再读点云）
产出时间对齐的 (source, target) 帧对。

DualLidarPcapReader 原本放在旧流程的 pipeline_h5_blosc.py 里，CachedDualLidarPcapReader
原本放在 src/detection/pair_pipeline.py 里，原样搬过来，让配准、检测、偏移估计、底图生成
共用同一个读取器，而不必导入旧流程或检测模型。
"""

import os
import re
import pickle
from datetime import datetime, timedelta

import numpy as np
from tqdm import tqdm
from ouster.sdk import client, pcap

from .io import ensure_directory


def parse_pcap_filename(pcap_path):
    """从pcap文件名中解析起始时间戳"""
    filename = os.path.basename(pcap_path)
    match = re.search(r'_(\d{8})_(\d{12,})', filename)

    if not match:
        raise ValueError(f"无法从文件名解析时间戳: {filename}")

    date_str = match.group(1)
    time_str = match.group(2)

    year = int(date_str[0:4])
    month = int(date_str[4:6])
    day = int(date_str[6:8])
    hour = int(time_str[0:2])
    minute = int(time_str[2:4])
    second = int(time_str[4:6])
    microsecond = int(time_str[6:12]) if len(time_str) >= 12 else 0

    return datetime(year, month, day, hour, minute, second, microsecond)


class DualLidarPcapReader:
    """双雷达PCAP文件读取器"""

    def __init__(self, source_pcap, source_json, target_pcap, target_json,
                 scan_interval_seconds=0.05, time_tolerance_ms=25, time_offset_us=0):
        self.scan_interval_seconds = scan_interval_seconds
        self.time_tolerance_seconds = time_tolerance_ms / 1000.0
        self.time_offset_seconds = time_offset_us / 1e6

        self.source_pcap_path = source_pcap
        self.target_pcap_path = target_pcap
        self.source_json_path = source_json
        self.target_json_path = target_json

        self.source_start_time = parse_pcap_filename(source_pcap)
        self.target_start_time = parse_pcap_filename(target_pcap)

        print(f"Source PCAP 起始时间: {self.source_start_time}")
        print(f"Target PCAP 起始时间: {self.target_start_time}")

        with open(source_json, 'r') as f:
            self.source_metadata = client.SensorInfo(f.read())
        with open(target_json, 'r') as f:
            self.target_metadata = client.SensorInfo(f.read())

        self.source_pcap_source = pcap.PcapMultiPacketReader(source_pcap, metadatas=[self.source_metadata])
        self.target_pcap_source = pcap.PcapMultiPacketReader(target_pcap, metadatas=[self.target_metadata])

        self.source_xyzlut = client.XYZLut(self.source_metadata)
        self.target_xyzlut = client.XYZLut(self.target_metadata)

        self.source_scans = client.ScansMulti(self.source_pcap_source).single_source(0)
        self.target_scans = client.ScansMulti(self.target_pcap_source).single_source(0)

        self.source_loss_info = None
        self.target_loss_info = None

    def read_scan_to_array(self, scan, xyzlut, columns):
        """将scan对象转换为numpy数组"""
        xyz = xyzlut(scan.field(client.ChanField.RANGE)).reshape(-1, 3)
        ranges = scan.field(client.ChanField.RANGE).astype(np.float32).flatten() / 1000.0
        reflectivity = scan.field(client.ChanField.REFLECTIVITY).astype(np.float32).flatten()
        near_ir = scan.field(client.ChanField.NEAR_IR).astype(np.float32).flatten()

        pcd_array = np.column_stack([xyz, ranges, reflectivity, near_ir])
        non_nan_mask = ~np.isnan(xyz).any(axis=1)
        pcd_array = pcd_array[non_nan_mask]

        scan_timestamp_ns = scan.timestamp[0]
        scan_time = datetime.fromtimestamp(scan_timestamp_ns / 1e9)

        return pcd_array, scan_time

    def collect_timestamps_with_loss_detection(self, scans, lidar_name, pcap_start_time, apply_offset=False):
        """收集时间戳并检测丢包"""
        timestamps_list = []
        packet_loss_events = []

        prev_scan_time = None
        logical_frame_idx = 0
        actual_frame_idx = 0
        total_lost_frames = 0
        first_scan_timestamp_ns = None

        for scan in tqdm(scans, desc=f"{lidar_name} 收集时间戳"):
            try:
                scan_timestamp_ns = scan.timestamp[0]

                if first_scan_timestamp_ns is None:
                    first_scan_timestamp_ns = scan_timestamp_ns

                time_offset_seconds = (scan_timestamp_ns - first_scan_timestamp_ns) / 1e9
                scan_time = pcap_start_time + timedelta(seconds=time_offset_seconds)

                if apply_offset:
                    scan_time = scan_time + timedelta(seconds=self.time_offset_seconds)

                if prev_scan_time is not None:
                    actual_interval = (scan_time - prev_scan_time).total_seconds()
                    expected_frames = round(actual_interval / self.scan_interval_seconds)

                    if expected_frames > 1:
                        lost_frames = expected_frames - 1
                        total_lost_frames += lost_frames
                        packet_loss_events.append({
                            'logical_frame_idx': logical_frame_idx,
                            'lost_frames': lost_frames,
                        })
                        logical_frame_idx += lost_frames

                timestamps_list.append((scan_time, logical_frame_idx, actual_frame_idx))
                prev_scan_time = scan_time
                logical_frame_idx += 1
                actual_frame_idx += 1

            except Exception as e:
                continue

        packet_loss_info = {
            'lidar_name': lidar_name,
            'total_actual_frames': actual_frame_idx,
            'total_logical_frames': logical_frame_idx,
            'total_lost_frames': total_lost_frames,
            'packet_loss_rate': (total_lost_frames / logical_frame_idx * 100) if logical_frame_idx > 0 else 0
        }

        return timestamps_list, packet_loss_info, first_scan_timestamp_ns

    def get_aligned_scan_pairs(self, columns):
        """生成器：产生时间对齐的扫描帧对"""
        print("\n第一遍扫描：收集时间戳...")
        source_timestamps, source_loss_info, source_first_ts = self.collect_timestamps_with_loss_detection(
            self.source_scans, "Source", self.source_start_time, apply_offset=False
        )

        target_timestamps, target_loss_info, target_first_ts = self.collect_timestamps_with_loss_detection(
            self.target_scans, "Target", self.target_start_time, apply_offset=True
        )

        self.source_loss_info = source_loss_info
        self.target_loss_info = target_loss_info

        print(f"Source: {len(source_timestamps)} 帧, 丢包率: {source_loss_info['packet_loss_rate']:.2f}%")
        print(f"Target: {len(target_timestamps)} 帧, 丢包率: {target_loss_info['packet_loss_rate']:.2f}%")

        if not source_timestamps or not target_timestamps:
            return

        # 计算重叠区间
        overlap_start = max(source_timestamps[0][0], target_timestamps[0][0])
        overlap_end = min(source_timestamps[-1][0], target_timestamps[-1][0])

        print(f"重叠时间: {overlap_start} 到 {overlap_end} ({(overlap_end - overlap_start).total_seconds():.1f}秒)")

        if overlap_start >= overlap_end:
            print("警告: 没有重叠时间段！")
            return

        # 计算对齐映射
        target_times_array = np.array([t[0].timestamp() for t in target_timestamps])
        alignment_map = {}

        for source_idx, (source_time, _, _) in enumerate(source_timestamps):
            if source_time < overlap_start or source_time > overlap_end:
                continue

            time_diffs = np.abs(target_times_array - source_time.timestamp())
            min_diff_idx = np.argmin(time_diffs)

            if time_diffs[min_diff_idx] <= self.time_tolerance_seconds:
                alignment_map[source_idx] = (min_diff_idx, time_diffs[min_diff_idx])

        print(f"找到 {len(alignment_map)} 对匹配帧")

        if not alignment_map:
            return

        first_source_idx = min(alignment_map.keys())
        last_source_idx = max(alignment_map.keys())
        first_target_idx = min(t_idx for t_idx, _ in alignment_map.values())
        last_target_idx = max(t_idx for t_idx, _ in alignment_map.values())

        # 第二遍：读取并处理配对的帧
        print("\n第二遍扫描：读取并处理帧...")

        source_pcap_source = pcap.PcapMultiPacketReader(self.source_pcap_path, metadatas=[self.source_metadata])
        target_pcap_source = pcap.PcapMultiPacketReader(self.target_pcap_path, metadatas=[self.target_metadata])

        target_window = {}
        target_idx = 0
        target_iter_active = True

        source_scans_iter = client.ScansMulti(source_pcap_source).single_source(0)
        target_scans_iter = iter(client.ScansMulti(target_pcap_source).single_source(0))

        source_idx = 0
        for source_scan in tqdm(source_scans_iter, desc="处理帧", total=len(source_timestamps)):
            if source_idx < first_source_idx:
                source_idx += 1
                continue
            elif source_idx > last_source_idx:
                break

            if source_idx in alignment_map:
                needed_target_idx, _ = alignment_map[source_idx]

                while target_iter_active and target_idx < first_target_idx:
                    try:
                        next(target_scans_iter)
                        target_idx += 1
                    except StopIteration:
                        target_iter_active = False
                        break

                while target_iter_active and needed_target_idx not in target_window and target_idx <= last_target_idx:
                    try:
                        target_scan = next(target_scans_iter)
                        scan_timestamp_ns = target_scan.timestamp[0]
                        time_offset_seconds = (scan_timestamp_ns - target_first_ts) / 1e9
                        target_scan_time = self.target_start_time + timedelta(seconds=time_offset_seconds)
                        target_scan_time = target_scan_time + timedelta(seconds=self.time_offset_seconds)
                        target_window[target_idx] = (target_scan, target_scan_time)

                        if len(target_window) > 200:
                            min_key = min(target_window.keys())
                            if min_key < needed_target_idx - 100:
                                del target_window[min_key]

                        target_idx += 1
                    except StopIteration:
                        target_iter_active = False
                        break

                if needed_target_idx in target_window:
                    target_scan, target_time = target_window[needed_target_idx]
                    scan_timestamp_ns = source_scan.timestamp[0]
                    time_offset_seconds = (scan_timestamp_ns - source_first_ts) / 1e9
                    source_time = self.source_start_time + timedelta(seconds=time_offset_seconds)

                    try:
                        source_pcd, _ = self.read_scan_to_array(source_scan, self.source_xyzlut, columns)
                        target_pcd, _ = self.read_scan_to_array(target_scan, self.target_xyzlut, columns)

                        aligned_timestamp = source_time + (target_time - source_time) / 2
                        yield source_pcd, target_pcd, aligned_timestamp, source_time, target_time

                    except Exception as e:
                        print(f"\n转换点云时出错: {e}")

            source_idx += 1


class CachedDualLidarPcapReader(DualLidarPcapReader):
    """在原读取器上加两个优化：

    1. **时间戳索引缓存** —— 原实现要把每个 pcap 解码两遍（第一遍收时间戳、第二遍
       读点云）。第一遍的结果缓存成 sidecar 后重跑可省掉一半解码时间。
       缓存的是**未加偏移的原始时间戳**，偏移在使用时才叠加，这样调 time_offset
       （例如逐对搜索最佳偏移）不会让缓存失效。
    2. **跳帧不解码** —— 按 output_hz 抽帧时，原实现会把要丢弃的帧也做完 XYZLut
       投影再丢掉。通过 keep_pair 谓词让被丢弃的帧直接返回 None，省掉这部分投影。
    """

    def __init__(self, *args, cache_dir=None, keep_pair=None,
                 time_offset_slope_ppm=0.0, **kwargs):
        self.cache_dir = cache_dir
        self.keep_pair = keep_pair
        # 两台雷达都是 TIME_FROM_INTERNAL_OSC（自由振荡器，无PTP/PPS同步），
        # 相对时钟频率有差，偏移在单个文件内会漂移。ppm 与 us/s 同量纲。
        self.time_offset_slope = float(time_offset_slope_ppm) * 1e-6
        self._pair_index = 0
        self._keep_current = True
        super().__init__(*args, **kwargs)

    def _cache_path(self, lidar_name):
        if not self.cache_dir:
            return None
        pcap_path = self.source_pcap_path if lidar_name == 'Source' else self.target_pcap_path
        stem = os.path.basename(pcap_path).replace('.pcap', '')
        # 只有扫描间隔会影响缓存内容（丢包判定用到它）；偏移不写进key
        tag = f"si{self.scan_interval_seconds}"
        return os.path.join(self.cache_dir, f"{stem}_{tag}_tsindex.pkl")

    def collect_timestamps_with_loss_detection(self, scans, lidar_name, pcap_start_time,
                                               apply_offset=False):
        cache_path = self._cache_path(lidar_name)
        cached = None

        if cache_path and os.path.exists(cache_path):
            try:
                with open(cache_path, 'rb') as f:
                    cached = pickle.load(f)
                print(f"  {lidar_name} 时间戳索引命中缓存: {os.path.basename(cache_path)}")
            except Exception as e:
                print(f"  {lidar_name} 缓存读取失败({e})，重新扫描")
                cached = None

        if cached is None:
            # 一律不加偏移地收集；丢包判定只看帧间隔，常数平移不影响结果
            timestamps, loss_info, first_ts = super().collect_timestamps_with_loss_detection(
                scans, lidar_name, pcap_start_time, apply_offset=False
            )
            if cache_path:
                try:
                    ensure_directory(os.path.dirname(cache_path))
                    with open(cache_path, 'wb') as f:
                        pickle.dump({'timestamps': timestamps, 'loss_info': loss_info,
                                     'first_ts': first_ts}, f)
                except Exception as e:
                    print(f"  {lidar_name} 缓存写入失败: {e}")
        else:
            timestamps = cached['timestamps']
            loss_info = cached['loss_info']
            first_ts = cached['first_ts']

        if apply_offset and (self.time_offset_seconds or self.time_offset_slope):
            # 时间原点取该 pcap 的起始时刻，与 estimate_drift 的约定一致
            t0 = timestamps[0][0] if timestamps else None
            shifted = []
            for t, li, ai in timestamps:
                dt = (t - t0).total_seconds()
                shift = self.time_offset_seconds + self.time_offset_slope * dt
                shifted.append((t + timedelta(seconds=shift), li, ai))
            timestamps = shifted

        return timestamps, loss_info, first_ts

    def read_scan_to_array(self, scan, xyzlut, columns):
        """被 keep_pair 判定为丢弃的帧直接返回 None，跳过昂贵的 XYZLut 投影。

        基类每对配对帧会先后调用本方法两次（source 用 source_xyzlut，target 用
        target_xyzlut），因此用 xyzlut 的身份来判断是不是一对的开始。
        """
        if xyzlut is self.source_xyzlut:
            self._keep_current = self.keep_pair is None or self.keep_pair(self._pair_index)
            self._pair_index += 1
        if not self._keep_current:
            return None, None
        return super().read_scan_to_array(scan, xyzlut, columns)
