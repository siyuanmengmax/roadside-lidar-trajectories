"""单点位置可靠度模型（只依赖距离和反射率）。原样搬自旧流程的
src/preprocessing/find_background.py，检测流程用它给每个点算 reliability 列。"""

import numpy as np
from numba import jit, prange


@jit(nopython=True, parallel=True)
def calculate_reliability(ranges, reflectivity):
    """
    使用Numba加速的LiDAR点可靠度模型，考虑0-100%范围的反射率
    参数:
    - ranges: 距离值（米）
    - reflectivity: 反射率值（0-255）
    返回:
    - 位置可靠度值（0-1范围内）
    """
    # 初始化可靠度数组
    reliability = np.zeros_like(ranges, dtype=np.float32)
    min_std = 0.5

    # 预计算常量 - 扩展到完整范围
    a_low = (3-min_std) / (90.0 * 90.0)  # 10%反射率时的系数
    a_high = (0.8-min_std) / (90.0 * 90.0)  # 90%反射率时的系数
    refl_factor = (a_low - a_high) / (90.0 - 10.0)  # 预计算插值因子

    # 计算0%和100%的系数
    a_at_0_percent = a_low + 10.0 * refl_factor
    a_at_100_percent = max(0.0, a_high - 10.0 * refl_factor)  # 确保不为负

    for i in prange(len(ranges)):  # 使用prange进行并行计算
        r = ranges[i]

        # 将反射率归一化到百分比
        refl = (reflectivity[i] / 255.0) * 100.0

        # 根据反射率计算系数（不需要限制范围）
        if refl == 0.0:
            a = a_at_0_percent
        elif refl < 10.0:
            # 0-10%范围内线性插值
            t = refl / 10.0
            a = a_at_0_percent * (1.0 - t) + a_low * t
        elif refl == 10.0:
            # 10%反射率时的系数
            a = a_low
        elif 10 < refl < 90.0:
            # 10-90%范围使用原来的线性插值
            a = a_low - (refl - 10.0) * refl_factor
        elif refl == 90.0:
            # 90%反射率时的系数
            a = a_high
        elif refl < 100.0:
            # 90-100%范围内线性插值
            t = (refl - 90.0) / 10.0
            a = a_high * (1.0 - t) + a_at_100_percent * t
        else:
            a = a_at_100_percent

        # 二次函数计算标准差（厘米）
        precision_std = a * (r * r) + min_std

        # 计算可靠度
        reliability[i] = max(0.0, 1.0 - 0.01 * precision_std)

    return reliability
