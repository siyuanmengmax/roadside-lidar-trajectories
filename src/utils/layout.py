"""数据目录的布局约定

    raw/<日期>/source/, raw/<日期>/target/      原始 pcap + json（只读）
    output/<日期>/
        registration/   merge_matrix.npy, source_ground_matrix.npy,
                        target_ground_matrix.npy, registration_params.json   步骤1
        ts_cache/       pcap 时间戳索引缓存                                  步骤1、2
        offsets/        每对 pcap 的时间偏移                                 步骤2
        detections/     <name>.h5, <name>.csv                                步骤2
        tracks/         <name>_tracks.csv                                    步骤3
        background/     background.npy（拼接）, background_source/target.npy 步骤4
        videos/         *.mp4                                                步骤4

各脚本的 --day <日期> 按这个约定推出所有路径；单独传的路径参数优先。
输入文件不在 detections/、tracks/ 里时（比如临时目录里的单个文件），轨迹和视频
就放在输入文件旁边，保持原来的行为。
"""

import os

RAW_ROOT = 'raw'
OUTPUT_ROOT = 'output'
STAGE_DIRS = ('detections', 'tracks', 'videos')


def day_paths(day):
    raw = os.path.join(RAW_ROOT, day)
    out = os.path.join(OUTPUT_ROOT, day)
    reg = os.path.join(out, 'registration')
    return {
        'source_folder': os.path.join(raw, 'source'),
        'target_folder': os.path.join(raw, 'target'),
        'registration_dir': reg,
        'merge_matrix_path': os.path.join(reg, 'merge_matrix.npy'),
        'source_ground_matrix_path': os.path.join(reg, 'source_ground_matrix.npy'),
        'target_ground_matrix_path': os.path.join(reg, 'target_ground_matrix.npy'),
        'cache_dir': os.path.join(out, 'ts_cache'),
        'offset_dir': os.path.join(out, 'offsets'),
        'detections_dir': os.path.join(out, 'detections'),
        'tracks_dir': os.path.join(out, 'tracks'),
        'background_path': os.path.join(out, 'background', 'background.npy'),
        'videos_dir': os.path.join(out, 'videos'),
    }


def fill_paths(args, mapping, fallback=None):
    """把还是 None 的路径参数补上：有 --day 时按约定推，否则用 fallback 里的旧默认值。

    :param mapping: {参数名: day_paths 的键}
    :param fallback: {参数名: 没有 --day 时的默认值}
    """
    paths = day_paths(args.day) if getattr(args, 'day', None) else None
    for arg, key in mapping.items():
        if getattr(args, arg, None) is not None:
            continue
        if paths is not None:
            setattr(args, arg, paths[key])
        elif fallback and arg in fallback:
            setattr(args, arg, fallback[arg])
    return args


def stage_output_dir(input_path, stage):
    """input_path 所在目录是某个阶段目录时，返回同一天的 stage 目录；否则返回输入所在目录"""
    folder = os.path.dirname(os.path.abspath(input_path))
    if os.path.basename(folder) in STAGE_DIRS:
        return os.path.join(os.path.dirname(folder), stage)
    return folder


def day_background_path(path):
    """当天底图：output/<日期>/background/background.npy（找不到返回 None）"""
    if not path:
        return None
    day_dir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    for bg in (os.path.join(day_dir, 'background', 'background.npy'),
               os.path.join(day_dir, 'background.npy')):     # 旧布局
        if os.path.exists(bg):
            return bg
    return None


def detections_h5_for_tracks(tracks_csv):
    """tracks/<name>_tracks.csv -> detections/<name>.h5（不存在返回 None）"""
    name = os.path.basename(tracks_csv).replace('_tracks.csv', '.h5')
    h5 = os.path.join(stage_output_dir(tracks_csv, 'detections'), name)
    return h5 if os.path.exists(h5) else None
