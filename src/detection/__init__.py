"""3D检测：预训练 VoxelNeXt 模型封装 + 两台雷达的框级融合

子模块（按需导入，它们会带进 h5py / ouster 等较重的依赖）：
    src.detection.pair_pipeline   单对 pcap 的检测流程（detect.py 逐对调用）
    src.detection.time_offset     两台雷达的时间偏移估计（detect.py 调用）
"""

from .detector import (
    PretrainedDetector,
    NUSCENES_TO_PROJECT,
    NUSCENES_LIDAR_HEIGHT,
    DEFAULT_OPENPCDET_ROOT,
    resolve_openpcdet_root,
)
from .fusion import (
    transform_boxes,
    bev_iou,
    late_fuse,
    assign_points_to_boxes,
    filter_by_point_count,
    DEFAULT_MIN_POINTS,
)

__all__ = [
    'PretrainedDetector',
    'NUSCENES_TO_PROJECT',
    'NUSCENES_LIDAR_HEIGHT',
    'DEFAULT_OPENPCDET_ROOT',
    'resolve_openpcdet_root',
    'transform_boxes',
    'bev_iou',
    'late_fuse',
    'assign_points_to_boxes',
    'filter_by_point_count',
    'DEFAULT_MIN_POINTS',
]
