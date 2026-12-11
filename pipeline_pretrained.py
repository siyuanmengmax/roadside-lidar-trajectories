"""预训练监督模型的双雷达检测流水线（替代 FRGB3D + MulDet3D）

与旧流程 pipeline_h5_blosc.py（已归档到 archive/）的区别：
1. 不再需要背景模型 —— 直接对原始点云推理
2. 晚融合：两台雷达各自在自身地面坐标系推理，再在世界系做框级融合
3. h5 只保存落在检测框内的点，体积比旧流程小两个数量级

输出格式与旧流程保持一致，下游 tracking_pretrained.py / visualize_bev.py 直接读取。
"""

import os
import argparse

import h5py
import hdf5plugin
import numpy as np
import pandas as pd

from src.utils.io import ensure_directory, transform_pcd
from src.utils.reliability import calculate_reliability
from src.detection.pretrained import (
    PretrainedDetector,
    late_fuse,
    assign_points_to_boxes,
    filter_by_point_count,
    DEFAULT_MIN_POINTS,
    resolve_openpcdet_root,
)
from src.utils.pcap_reader import CachedDualLidarPcapReader

# h5 里每帧点云的列，与旧流程一致，保证下游 data_loader_h5.py 能直接读
OUTPUT_COLUMNS = ['x', 'y', 'z', 'range', 'reflectivity', 'near_ir',
                  'dynamic_mask', 'reliability', 'lidar_source', 'cluster_id']

INPUT_COLUMNS = ['x', 'y', 'z', 'range', 'reflectivity', 'near_ir']


class _Prefetcher:
    """后台线程预取，让 CPU 侧（解码/变换/体素化）与 GPU 推理重叠。

    用线程而不是进程：重活都在释放GIL的C扩展里（ouster SDK 解码、numpy、numba），
    而且每帧要传约9MB的点云，走进程间拷贝反而得不偿失。
    """

    def __init__(self, generator, size=3):
        import queue
        import threading

        self.queue = queue.Queue(maxsize=size)
        self._sentinel = object()
        self._error = None

        def _worker():
            try:
                for item in generator:
                    self.queue.put(item)
            except BaseException as e:      # 传回主线程再抛，避免静默吞掉
                self._error = e
            finally:
                self.queue.put(self._sentinel)

        self.thread = threading.Thread(target=_worker, daemon=True)
        self.thread.start()

    def __iter__(self):
        while True:
            item = self.queue.get()
            if item is self._sentinel:
                if self._error is not None:
                    raise self._error
                return
            yield item


def build_frame_points(source_pcd, target_pcd, source_ground_matrix, target_ground_matrix,
                       merge_matrix, source_lidar_id, target_lidar_id):
    """把两台雷达的原始点云变换到各自地面坐标系和世界系。

    :return: (source_ground, target_ground, world_points)
        source_ground / target_ground: 各雷达地面归一化坐标系，供模型推理
        world_points: (N, 9) 世界系，列为 INPUT_COLUMNS + [dynamic_mask, reliability, lidar_source]
    """
    r_idx = INPUT_COLUMNS.index('range')
    refl_idx = INPUT_COLUMNS.index('reflectivity')

    source_ground = transform_pcd(source_pcd, source_ground_matrix)
    target_ground = transform_pcd(target_pcd, target_ground_matrix)

    # reliability 只依赖距离和反射率，与背景模型无关，删掉 FRGB3D 后依然可算，
    # 下游 MulTrack3D 的可靠度加权采样仍然成立
    source_rel = calculate_reliability(source_pcd[:, r_idx], source_pcd[:, refl_idx])
    target_rel = calculate_reliability(target_pcd[:, r_idx], target_pcd[:, refl_idx])

    source_world = transform_pcd(source_ground, merge_matrix)

    def decorate(pcd, rel, lidar_id):
        return np.column_stack([
            pcd,
            np.ones(len(pcd), np.float32),          # dynamic_mask 占位，稍后按框内外重写
            rel,
            np.full(len(pcd), lidar_id, np.float32),
        ])

    world_points = np.row_stack([
        decorate(source_world, source_rel, source_lidar_id),
        decorate(target_ground, target_rel, target_lidar_id),
    ])

    return source_ground, target_ground, world_points


def cpu_stage(reader, detector, matrices, args):
    """生产者：解码 -> 坐标变换 -> reliability -> 体素化。**全部是CPU**。

    单独拆出来是为了丢进后台线程，与 GPU 推理重叠。实测这部分约占单帧的 2/3。

    :yield: (batch, world_points, aligned_time, source_time, target_time)
    """
    for source_pcd, target_pcd, aligned_time, source_time, target_time in \
            reader.get_aligned_scan_pairs(INPUT_COLUMNS):

        if source_pcd is None:      # 被 keep_pair 跳过的帧，没做投影
            continue

        source_ground, target_ground, world_points = build_frame_points(
            source_pcd, target_pcd,
            matrices['source_ground'], matrices['target_ground'], matrices['merge'],
            args.source_lidar_id, args.target_lidar_id,
        )

        src_input, _ = detector.prepare_cloud(source_ground, INPUT_COLUMNS)
        tgt_input, _ = detector.prepare_cloud(target_ground, INPUT_COLUMNS)
        batch = detector.preprocess([src_input, tgt_input])

        yield batch, world_points, aligned_time, source_time, target_time


def gpu_stage(detector, batch, world_points, matrices, args):
    """消费者：前向 -> 晚融合 -> 框内点归属 -> 点数过滤

    :return: (kept_points, fused, counts)
        kept_points: (M, 10) 只含框内点，列为 OUTPUT_COLUMNS
        fused: 融合后的检测结果 dict
        counts: 每个框的框内点数
    """
    detections = detector.infer_batch(batch)

    # source 的框要经 merge_matrix 到世界系；target 的地面系就是世界系
    fused = late_fuse(detections,
                      [matrices['merge'], np.eye(4)],
                      iou_thresh=args.fusion_iou_thresh)

    cluster_id = assign_points_to_boxes(world_points[:, :3], fused['boxes'])
    min_points = DEFAULT_MIN_POINTS if args.min_points_in_box < 0 else args.min_points_in_box
    fused, cluster_id, counts = filter_by_point_count(fused, cluster_id,
                                                      min_points=min_points)

    in_box = cluster_id >= 0
    kept = np.column_stack([world_points[in_box], cluster_id[in_box].astype(np.float32)])
    # dynamic_mask：框内点即为动态目标点
    kept[:, OUTPUT_COLUMNS.index('dynamic_mask')] = 1.0

    return kept.astype(np.float32), fused, counts


def make_bbox_records(fused, counts, kept_points, frame_idx, frame_name):
    """生成与旧流程 CSV 完全同构的 bbox 记录。

    字段沿用旧schema，其中两个含义有变（已在 README 说明）：
      avg_eps        -> 跨雷达一致性（两台都检出时为 BEV IoU，单台检出为 0）
      avg_reliability-> 框内点的平均 reliability，含义不变
    """
    rel_idx = OUTPUT_COLUMNS.index('reliability')
    cid_idx = OUTPUT_COLUMNS.index('cluster_id')

    records = []
    for k in range(len(fused['boxes'])):
        box = fused['boxes'][k]
        member = kept_points[kept_points[:, cid_idx] == k]
        avg_rel = float(member[:, rel_idx].mean()) if len(member) else 0.0

        records.append({
            'cluster_id': k,
            'label': int(fused['project_labels'][k]),
            'confidence': float(fused['scores'][k]),
            'x': float(box[0]), 'y': float(box[1]), 'z': float(box[2]),
            # OpenPCDet 的 dx 沿朝向 -> 对应旧schema的 l，dy -> w
            'w': float(box[4]), 'l': float(box[3]), 'h': float(box[5]),
            'yaw': float(box[6]),
            'avg_eps': float(fused['agreement'][k]),
            'avg_reliability': avg_rel,
            'num_points': int(counts[k]) if k < len(counts) else len(member),
            'frame_id': frame_idx,
            'frame_name': frame_name,
            'num_sensors': int(fused['num_sensors'][k]),
            'class_name': str(fused['labels'][k]),
        })
    return records


def main(args):
    ensure_directory(args.output_folder_path)

    print("\n加载变换矩阵...")
    matrices = {
        'source_ground': np.load(args.source_ground_matrix_path),
        'target_ground': np.load(args.target_ground_matrix_path),
        'merge': np.load(args.merge_matrix_path),
    }

    print("\n加载预训练检测模型...")
    detector = PretrainedDetector(
        cfg_file=args.cfg_file,
        ckpt_path=args.ckpt_path,
        openpcdet_root=args.openpcdet_root,
        z_sensor_offset=args.z_sensor_offset,
        score_thresh=args.score_thresh,
        point_cloud_range=args.point_cloud_range,
    )
    print(f"  模型类别: {detector.class_names}")
    print(f"  检测范围: {detector.point_cloud_range.tolist()}")
    print(f"  置信度阈值: {args.score_thresh}  框内最少点数: {args.min_points_in_box}")

    input_hz = 1.0 / args.scan_interval_seconds
    frame_skip = max(1, int(round(input_hz / args.output_hz)))

    print("\n初始化双雷达读取器...")
    reader = CachedDualLidarPcapReader(
        args.source_pcap_path, args.source_json_path,
        args.target_pcap_path, args.target_json_path,
        scan_interval_seconds=args.scan_interval_seconds,
        time_tolerance_ms=args.time_tolerance_ms,
        time_offset_us=args.time_offset_us,
        cache_dir=args.cache_dir,
        time_offset_slope_ppm=args.time_offset_slope_ppm,
        # 抽帧在解码之前决定，被丢弃的帧不做 XYZLut 投影
        keep_pair=lambda i: i % frame_skip == 0,
    )

    compression_filter = None
    if args.compression == 'blosc':
        compression_filter = hdf5plugin.Blosc(
            cname=args.blosc_compressor, clevel=args.blosc_clevel,
            shuffle=hdf5plugin.Blosc.BITSHUFFLE,
        )

    print(f"\n开始处理，输出: {args.output_hdf5_path}")
    print(f"频率: 输入{input_hz:.0f}Hz -> 输出{input_hz/frame_skip:.0f}Hz (每{frame_skip}帧取1帧)")
    print(f"预取队列: {args.prefetch} 帧")

    all_bboxes = []
    frame_names_list = []
    frame_indices_list = []
    frame_idx = 0
    total_points_kept = 0
    consecutive_errors = 0

    try:
        with h5py.File(args.output_hdf5_path, 'w') as hf:
            hf.attrs['source_lidar_id'] = args.source_lidar_id
            hf.attrs['target_lidar_id'] = args.target_lidar_id
            hf.attrs['columns'] = OUTPUT_COLUMNS
            hf.attrs['compression'] = args.compression
            hf.attrs['detector_cfg'] = str(args.cfg_file)
            hf.attrs['detector_ckpt'] = os.path.basename(str(args.ckpt_path))
            hf.attrs['score_thresh'] = args.score_thresh
            hf.attrs['min_points_in_box'] = args.min_points_in_box
            hf.attrs['fusion'] = 'late'
            hf.attrs['fusion_iou_thresh'] = args.fusion_iou_thresh
            hf.attrs['z_sensor_offset'] = args.z_sensor_offset
            hf.attrs['time_offset_us'] = args.time_offset_us
            hf.attrs['time_offset_slope_ppm'] = args.time_offset_slope_ppm
            hf.attrs['stores_only_in_box_points'] = True
            hf.attrs['source_pcap'] = os.path.basename(args.source_pcap_path)
            hf.attrs['target_pcap'] = os.path.basename(args.target_pcap_path)
            hf.attrs['input_hz'] = input_hz
            hf.attrs['output_hz'] = input_hz / frame_skip

            frames_group = hf.create_group('frames')

            producer = cpu_stage(reader, detector, matrices, args)
            if args.prefetch > 0:
                producer = _Prefetcher(producer, size=args.prefetch)

            for batch, world_points, aligned_time, source_time, target_time in producer:
                try:
                    kept, fused, counts = gpu_stage(
                        detector, batch, world_points, matrices, args
                    )

                    timestamp_str = aligned_time.strftime("%Y%m%d_%H%M%S%f")
                    frame_name = f"boston_fuse_{timestamp_str}"

                    all_bboxes.extend(
                        make_bbox_records(fused, counts, kept, frame_idx, frame_name)
                    )

                    if compression_filter is not None:
                        dataset = frames_group.create_dataset(
                            frame_name, data=kept, **compression_filter)
                    else:
                        dataset = frames_group.create_dataset(frame_name, data=kept)

                    dataset.attrs['frame_id'] = frame_idx
                    dataset.attrs['frame_name'] = frame_name
                    dataset.attrs['aligned_timestamp'] = aligned_time.isoformat()
                    dataset.attrs['source_timestamp'] = source_time.isoformat()
                    dataset.attrs['target_timestamp'] = target_time.isoformat()
                    dataset.attrs['num_points'] = len(kept)
                    dataset.attrs['num_clusters'] = len(fused['boxes'])

                    frame_names_list.append(frame_name)
                    frame_indices_list.append(frame_idx)
                    total_points_kept += len(kept)
                    frame_idx += 1
                    consecutive_errors = 0

                except Exception as e:
                    consecutive_errors += 1
                    print(f"\n处理第 {frame_idx} 帧时出错 "
                          f"(连续第{consecutive_errors}次): {e}")
                    if consecutive_errors >= args.max_consecutive_frame_errors:
                        raise RuntimeError(
                            f"连续 {consecutive_errors} 帧处理失败，怀疑GPU/CUDA "
                            f"context已损坏，放弃该pair（最后一次错误: {e}）") from e
                    continue

            hf.attrs['num_frames'] = frame_idx

            if frame_names_list:
                hf.create_dataset('frame_index/names', data=np.array(frame_names_list, dtype='S'))
                hf.create_dataset('frame_index/ids', data=np.array(frame_indices_list, dtype=np.int32))

            if all_bboxes:
                print("\n保存边界框...")
                bbox_group = hf.create_group('bboxes')
                bbox_df = pd.DataFrame(all_bboxes)
                for col in bbox_df.columns:
                    if col in ('frame_name', 'class_name'):
                        bbox_group.create_dataset(col, data=np.array(bbox_df[col].values, dtype='S'))
                    else:
                        bbox_group.create_dataset(col, data=bbox_df[col].values)
                bbox_group.attrs['num_bboxes'] = len(all_bboxes)
                bbox_group.attrs['columns'] = list(bbox_df.columns)
    except Exception:
        for p in (args.output_hdf5_path, args.output_hdf5_path.replace('.h5', '.csv')):
            if os.path.exists(p):
                os.remove(p)
                print(f"  已删除不完整输出: {p}")
        raise

    if all_bboxes:
        csv_path = args.output_hdf5_path.replace('.h5', '.csv')
        pd.DataFrame(all_bboxes).to_csv(csv_path, index=False)
        print(f"保存CSV: {csv_path}")

    if os.path.exists(args.output_hdf5_path):
        size_gb = os.path.getsize(args.output_hdf5_path) / (1024 ** 3)
        n_two = sum(1 for b in all_bboxes if b['num_sensors'] == 2)
        print(f"\n{'='*70}")
        print("处理完成！")
        print(f"{'='*70}")
        print(f"输出文件: {args.output_hdf5_path}")
        print(f"文件大小: {size_gb:.3f} GB")
        print(f"总帧数: {frame_idx}")
        print(f"总检测框: {len(all_bboxes)}  平均每帧: "
              f"{len(all_bboxes)/frame_idx if frame_idx else 0:.1f}")
        print(f"双雷达一致检出: {n_two} "
              f"({100*n_two/len(all_bboxes) if all_bboxes else 0:.1f}%)")
        print(f"保存点数: {total_points_kept} "
              f"(平均每帧 {total_points_kept/frame_idx if frame_idx else 0:.0f})")
        print(f"{'='*70}\n")


def build_parser():
    parser = argparse.ArgumentParser(description="预训练模型双雷达检测流水线（晚融合）")

    parser.add_argument("--source_pcap_path", required=True)
    parser.add_argument("--source_json_path", required=True)
    parser.add_argument("--target_pcap_path", required=True)
    parser.add_argument("--target_json_path", required=True)

    parser.add_argument("--output_folder_path", default="output/detections")
    parser.add_argument("--output_hdf5_path", required=True)
    parser.add_argument("--cache_dir", default="output/ts_cache",
                        help="时间戳索引缓存目录，重跑时可跳过第一遍pcap解码")

    parser.add_argument("--merge_matrix_path", default="output/merge_matrix.npy")
    parser.add_argument("--source_ground_matrix_path", default="output/source_ground_matrix.npy")
    parser.add_argument("--target_ground_matrix_path", default="output/target_ground_matrix.npy")

    # 模型
    parser.add_argument("--cfg_file", default="cfgs/nuscenes_models/cbgs_voxel0075_voxelnext.yaml",
                        help="相对 OpenPCDet tools/ 的配置路径")
    parser.add_argument("--ckpt_path", default="checkpoints/cbgs_voxel0075_voxelnext_nds6665.pth")
    parser.add_argument("--openpcdet_root", default=None,
                        help="OpenPCDet 仓库根目录；不传时读环境变量 OPENPCDET_ROOT")
    parser.add_argument("--z_sensor_offset", type=float, default=1.84,
                        help="地面归一化点云下移量，使地面落在模型期望高度（nuScenes=1.84）")
    parser.add_argument("--score_thresh", type=float, default=0.45)
    parser.add_argument("--min_points_in_box", type=int, default=-1,
                        help="框内最少点数。-1 表示按类别取阈值（行人/两轮车5，车辆20），"
                             "详见 fusion.DEFAULT_MIN_POINTS；给正整数则所有类别统一")
    parser.add_argument("--fusion_iou_thresh", type=float, default=0.3)
    parser.add_argument("--point_cloud_range", type=float, nargs=6, default=None,
                        help="覆盖模型配置的检测范围 xmin ymin zmin xmax ymax zmax")
    parser.add_argument("--max_consecutive_frame_errors", type=int, default=10,
                        help="连续这么多帧处理失败就放弃整个pair。多路并发共享一块GPU"
                             "时实测会偶发 CUDA illegal memory access，一旦发生，同一"
                             "进程里的CUDA context通常已损坏，继续跑只会逐帧重复报错、"
                             "静默产出空文件却仍报处理成功")

    # 时间对齐
    parser.add_argument("--scan_interval_seconds", type=float, default=0.05)
    parser.add_argument("--time_tolerance_ms", type=float, default=25)
    parser.add_argument("--time_offset_us", type=int, default=900000,
                        help="时间偏移的常数项，对应 target pcap 起始时刻")
    parser.add_argument("--time_offset_slope_ppm", type=float, default=0.0,
                        help="时间偏移的线性漂移项(ppm=us/s)。两台雷达用各自的内部"
                             "振荡器自由运行，长文件内偏移会漂移，实测约 -180ppm")
    parser.add_argument("--output_hz", type=float, default=10)
    parser.add_argument("--prefetch", type=int, default=3,
                        help="后台预取队列长度，让CPU解码与GPU推理重叠。0=关闭")

    # 压缩
    parser.add_argument("--compression", default='blosc',
                        choices=['blosc', 'gzip', 'lzf', 'none'])
    parser.add_argument("--blosc_compressor", default='zstd',
                        choices=['zstd', 'lz4', 'blosclz'])
    parser.add_argument("--blosc_clevel", type=int, default=5,
                        help="zstd压缩级别。9->5 基本不增大文件但明显更快")

    parser.add_argument("--source_lidar_id", type=int, default=0)
    parser.add_argument("--target_lidar_id", type=int, default=1)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.openpcdet_root = resolve_openpcdet_root(args.openpcdet_root)

    print(f"\n{'='*70}")
    print("预训练模型检测流水线（晚融合）")
    print(f"{'='*70}")
    print(f"Source: {os.path.basename(args.source_pcap_path)}")
    print(f"Target: {os.path.basename(args.target_pcap_path)}")
    print(f"输出:   {args.output_hdf5_path}")
    print(f"{'='*70}")

    main(args)
