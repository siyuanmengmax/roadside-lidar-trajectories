"""基于预训练监督模型的3D检测（替代 FRGB3D + MulDet3D 的无监督流程）"""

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
