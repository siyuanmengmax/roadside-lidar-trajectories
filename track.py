"""基于检测框的轻量跟踪：读 src/detection/pair_pipeline.py 的输出，产出轨迹

输入：<name>.csv 或 <name>.h5（bboxes 组），二者schema一致
输出：<name>_tracks.csv，每行是某帧某条轨迹的状态，含速度估计（SSM 需要）

两种用法：
  --input <name>.csv      跟踪单个文件，打印详细统计
  --input_dir <目录>       跟踪目录下所有检测CSV（跳过 *_tracks.csv），已有
                           _tracks.csv 的默认跳过，加 --overwrite 重跑

输出位置：输入在 output/<日期>/detections/ 下时，写到 output/<日期>/tracks/；
否则写在输入文件旁边。--output_dir 可以显式指定。
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.tracking.bbox_tracker import BBox3DTracker, Track
from src.utils.layout import stage_output_dir, day_paths

CLASS_NAMES = ['person', 'bicycle', 'small vehicle', 'large vehicle', 'other']


def load_detections(path):
    """从检测CSV或H5读入逐帧的检测框"""
    if path.endswith('.h5'):
        import h5py, hdf5plugin  # noqa
        with h5py.File(path, 'r') as hf:
            g = hf['bboxes']
            data = {}
            for col in g.keys():
                v = g[col][:]
                if v.dtype.kind == 'S':
                    v = [x.decode('utf-8') for x in v]
                data[col] = v
        df = pd.DataFrame(data)
    else:
        df = pd.read_csv(path)

    required = {'frame_id', 'x', 'y', 'z', 'w', 'l', 'h', 'yaw', 'label', 'confidence'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"检测文件缺少必要字段: {sorted(missing)}")

    if 'num_sensors' not in df.columns:
        df['num_sensors'] = 1
    if 'class_name' not in df.columns:
        df['class_name'] = df['label'].map(lambda i: CLASS_NAMES[int(i)])

    return df


def default_output_path(input_path, output_dir=None):
    name = os.path.splitext(os.path.basename(input_path))[0] + '_tracks.csv'
    return os.path.join(output_dir or stage_output_dir(input_path, 'tracks'), name)


def track_file(input_path, args, verbose=True):
    """跟踪单个检测文件。返回轨迹 DataFrame（没有轨迹时为 None）和帧数"""
    if verbose:
        print(f"\n加载检测结果: {input_path}")
    df = load_detections(input_path)
    frame_ids = sorted(df['frame_id'].unique())
    if verbose:
        print(f"  {len(df)} 个检测框, {len(frame_ids)} 帧")

    frame_names = {}
    if 'frame_name' in df.columns:
        frame_names = df.groupby('frame_id')['frame_name'].first().to_dict()

    Track.reset_ids()
    tracker = BBox3DTracker(
        dt=1.0 / args.input_hz,
        iou_thresh=args.iou_thresh,
        dist_gate=args.dist_gate,
        max_age=args.max_age,
        min_hits=args.min_hits,
        require_dual_sensor_birth=args.require_dual_sensor_birth,
    )

    grouped = {fid: g for fid, g in df.groupby('frame_id')}
    records = []

    for fid in tqdm(frame_ids, desc="跟踪", disable=not verbose):
        g = grouped[fid]
        # OpenPCDet 框格式是 [x,y,z,dx,dy,dz,heading]，CSV里 l=dx, w=dy, h=dz
        boxes = g[['x', 'y', 'z', 'l', 'w', 'h', 'yaw']].to_numpy(np.float32)

        active = tracker.update(
            boxes,
            g['confidence'].to_numpy(np.float32),
            g['label'].to_numpy(np.int32),
            g['class_name'].tolist(),
            g['num_sensors'].to_numpy(np.int32),
        )

        for t in active:
            b, v = t['box'], t['velocity']
            records.append({
                'frame_id': int(fid),
                'frame_name': frame_names.get(fid, ''),
                'track_id': t['track_id'],
                'label': int(t['label']),
                'class_name': t['class_name'],
                'x': float(b[0]), 'y': float(b[1]), 'z': float(b[2]),
                'l': float(b[3]), 'w': float(b[4]), 'h': float(b[5]),
                'yaw': float(b[6]),
                'vx': float(v[0]), 'vy': float(v[1]), 'vz': float(v[2]),
                'speed': float(np.hypot(v[0], v[1])),
                'score': float(t['score']),
                'hits': t['hits'],
                'age': t['age'],
                'max_num_sensors': t['max_num_sensors'],
            })

    if not records:
        return None, len(frame_ids)
    return pd.DataFrame(records), len(frame_ids)


def find_detection_csvs(input_dir):
    """目录下的检测CSV：排除跟踪输出 *_tracks.csv"""
    paths = sorted(glob.glob(os.path.join(input_dir, '*.csv')))
    return [p for p in paths if not p.endswith('_tracks.csv')]


def run_batch(args):
    inputs = find_detection_csvs(args.input_dir)
    if not inputs:
        print(f"{args.input_dir} 下没有找到检测CSV")
        return

    todo = [p for p in inputs if args.overwrite
            or not os.path.exists(default_output_path(p, args.output_dir))]
    print(f"\n{args.input_dir}: 共 {len(inputs)} 个检测文件，"
          f"{len(inputs) - len(todo)} 个已有轨迹跳过，待跟踪 {len(todo)} 个")

    failed = []
    total_tracks = 0
    for path in tqdm(todo, desc="跟踪文件"):
        name = os.path.basename(path)
        try:
            out, n_frames = track_file(path, args, verbose=False)
        except Exception as e:
            tqdm.write(f"  失败 {name}: {e}")
            failed.append(name)
            continue
        if out is None:
            tqdm.write(f"  {name}: {n_frames} 帧，没有已确认轨迹")
            continue
        out_path = default_output_path(path, args.output_dir)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        out.to_csv(out_path, index=False)
        n = out['track_id'].nunique()
        total_tracks += n
        tqdm.write(f"  {name}: {n_frames} 帧，{n} 条轨迹")

    print(f"\n完成 {len(todo) - len(failed)}/{len(todo)} 个文件，共 {total_tracks} 条轨迹")
    if failed:
        print(f"失败 {len(failed)} 个: {failed}")


def main(args):
    if args.input_dir:
        run_batch(args)
        return

    out, n_frames = track_file(args.input, args)
    if out is None:
        print("没有产生任何已确认轨迹")
        return

    output_path = args.output or default_output_path(args.input, args.output_dir)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    out.to_csv(output_path, index=False)

    lengths = out.groupby('track_id').size()
    print(f"\n{'='*70}")
    print("跟踪完成")
    print(f"{'='*70}")
    print(f"输出: {output_path}")
    print(f"轨迹条数: {out['track_id'].nunique()}")
    print(f"轨迹点数: {len(out)}")
    print(f"轨迹长度 中位数/均值/最长: {lengths.median():.0f} / {lengths.mean():.1f} / {lengths.max()}")
    print(f"平均每帧活跃轨迹: {len(out)/n_frames:.1f}")

    per_class = out.groupby('class_name')['track_id'].nunique().sort_values(ascending=False)
    print("\n按类别的轨迹数:")
    for name, n in per_class.items():
        sub = out[out['class_name'] == name]
        print(f"  {name:<22} {n:5d} 条   中位速度 {sub['speed'].median():5.2f} m/s")

    dual = out.groupby('track_id')['max_num_sensors'].max()
    print(f"\n双雷达确认过的轨迹: {(dual >= 2).sum()} / {len(dual)} "
          f"({100*(dual >= 2).mean():.1f}%)")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="基于检测框的轻量3D多目标跟踪")
    parser.add_argument("--day", default=None,
                        help="录制日期，如 2025-09-18：跟踪 output/<日期>/detections/ 下全部文件")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--input", help="单个检测结果 .csv 或 .h5")
    src.add_argument("--input_dir", help="批量模式：跟踪该目录下所有检测CSV")
    parser.add_argument("--output", default=None,
                        help="输出轨迹CSV路径（仅单文件模式）")
    parser.add_argument("--output_dir", default=None,
                        help="轨迹输出目录。默认：输入在 detections/ 下时写到同一天的 tracks/，否则写在输入旁边")
    parser.add_argument("--overwrite", action='store_true',
                        help="批量模式下重跑已有 _tracks.csv 的文件")
    parser.add_argument("--input_hz", type=float, default=10, help="检测结果的帧率")

    parser.add_argument("--iou_thresh", type=float, default=0.1)
    parser.add_argument("--dist_gate", type=float, default=None,
                        help="IoU为0时的中心距离兜底阈值（米）。不传时按类别用默认值"
                             "（行人0.6/自行车1.2/小车3.0/大车4.0/其他2.0），传值会"
                             "覆盖为所有类别统一使用该值")
    parser.add_argument("--max_age", type=int, default=5,
                        help="连续多少帧未匹配即删除轨迹")
    parser.add_argument("--min_hits", type=int, default=3,
                        help="连续命中多少帧才确认轨迹")
    parser.add_argument("--require_dual_sensor_birth", action='store_true',
                        help="只允许双雷达一致的检测起新轨迹。本项目source雷达视野受遮挡，"
                             "双雷达一致率仅约8%%，开启会大量丢目标，默认关闭")

    args = parser.parse_args()
    if not args.input and not args.input_dir:
        if not args.day:
            parser.error("请给 --day、--input_dir 或 --input 之一")
        args.input_dir = day_paths(args.day)['detections_dir']
    if args.input_dir and args.output:
        parser.error("--output 只能用于单文件模式 --input")
    main(args)
