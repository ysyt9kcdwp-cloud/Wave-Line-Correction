"""
line_correct.py — 直线拟合与矫正模块
Line Fitting & Correction Module
===================================
核心功能：
  - 最小二乘 / RANSAC 直线拟合
  - 波浪线条 → 标准直线矫正（保留端点）
  - 局部弯曲段自适应矫正
  - 全图像批量矫正
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional, Callable
from line_detect import detect_and_analyze, find_endpoints
from utils import resample_contour


# ============================================================
#  1. 直线拟合 / Straight Line Fitting
# ============================================================

def fit_line_ls(pts: np.ndarray) -> Tuple[float, float, float, float]:
    """
    最小二乘法拟合直线：y = kx + b（垂直线用 x = c 表示）。
    Least-squares line fitting.

    参数:
        pts: N×2 点阵

    返回:
        (k, b, x0, y0): 直线参数
          - k: 斜率；若为垂直线则为 inf
          - b: 截距
          - (x0, y0): 直线上一点（即 pts 的均值中心）
    """
    if len(pts) < 2:
        return 0.0, 0.0, 0.0, 0.0

    x = pts[:, 0]
    y = pts[:, 1]
    x0, y0 = np.mean(x), np.mean(y)

    # 判断是否接近垂直线
    if np.std(x) < 0.5:
        # 垂直线：x = x0
        return float('inf'), x0, x0, y0

    # 最小二乘
    A = np.vstack([x - x0, np.ones_like(x)]).T
    coeffs, *_ = np.linalg.lstsq(A, y - y0, rcond=None)
    k = coeffs[0]
    b = y0 - k * x0

    return k, b, x0, y0


def fit_line_ransac(
    pts: np.ndarray,
    max_trials: int = 500,
    inlier_threshold: float = 2.0,
    min_inliers: int = 10,
) -> Optional[Dict]:
    """
    RANSAC 鲁棒直线拟合（对离群点不敏感）。
    Robust line fitting via RANSAC.

    适合线条中含有局部扭曲或噪声点的情况。

    参数:
        pts:              N×2 点阵
        max_trials:       最大随机采样次数
        inlier_threshold: 内点判定距离阈值（像素）
        min_inliers:      最少内点数

    返回:
        result dict 或 None（拟合失败）:
          - 'k', 'b': 直线参数 y = kx + b
          - 'inliers': 内点索引
          - 'outliers': 外点索引
          - 'n_inliers': 内点数量
    """
    if len(pts) < 4:
        return None

    n = len(pts)
    best_k, best_b = 0.0, 0.0
    best_inliers = []
    best_score = -1

    for _ in range(max_trials):
        # 随机选 2 个点
        idx = np.random.choice(n, 2, replace=False)
        p1, p2 = pts[idx[0]], pts[idx[1]]

        # 计算直线
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if abs(dx) < 1e-6:
            k = float('inf')
            b = p1[0]
            # 垂直距离 = |x - b|
            dists = np.abs(pts[:, 0] - b)
        else:
            k = dy / dx
            b = p1[1] - k * p1[0]
            # 点到直线距离
            dists = np.abs(k * pts[:, 0] - pts[:, 1] + b) / np.sqrt(k * k + 1)

        inliers = np.where(dists < inlier_threshold)[0]
        score = len(inliers)

        if score > best_score:
            best_score = score
            best_k, best_b = k, b
            best_inliers = inliers

    if best_score < min_inliers:
        return None

    # 用所有内点重新拟合
    inlier_pts = pts[best_inliers]
    k, b, _, _ = fit_line_ls(inlier_pts)
    outlier_idx = np.setdiff1d(np.arange(n), best_inliers)

    return {
        'k': k,
        'b': b,
        'inliers': best_inliers,
        'outliers': outlier_idx,
        'n_inliers': best_score,
    }


# ============================================================
#  2. 单条线条矫正 / Single Line Correction
# ============================================================

def correct_line(
    pts: np.ndarray,
    analysis: Dict,
    method: str = 'adaptive',
    straight_threshold: float = 3.0,
    smooth_alpha: float = 0.3,
) -> Optional[np.ndarray]:
    """
    矫正一条波浪/弯曲线条 → 标准直线。
    Correct a wavy/curved line to a straight line.

    核心策略（method='adaptive'）:
      1. 直线 → 不做任何修改
      2. 波浪线 → 将点投影到端点连线上 + 自适应平滑
      3. 弯曲 → 分段线性化 + 端点保留

    参数:
        pts:               N×2 原始线条点阵
        analysis:          analyze_line_waviness() 的分析结果
        method:            矫正方法:
          - 'projection':  将点投射到端点连线上（简单直接）
          - 'ransac':      用 RANSAC 拟合直线，再到直线上重采样
          - 'adaptive':    根据线型自动选择最佳策略
        straight_threshold: 判定为"直"的阈值
        smooth_alpha:      平滑系数（0-1），越大越贴近原始曲线

    返回:
        corrected_pts: 矫正后的 N×2 点阵，或 None（无须矫正）
    """
    if len(pts) < 2:
        return None

    line_type = analysis.get('type', 'unknown')

    # 直线 → 不处理
    if line_type == 'straight':
        return None

    if method == 'adaptive':
        if line_type == 'wavy':
            # 波浪线：投影 + 自适应平滑
            return _correct_wavy_line(pts, analysis, smooth_alpha)
        elif line_type == 'curved':
            # 弯曲：分段投影 + 端点保留
            return _correct_curved_line(pts, analysis, smooth_alpha)
        else:
            # 未知类型：保守处理
            return _correct_wavy_line(pts, analysis, smooth_alpha * 0.5)
    elif method == 'projection':
        return _project_to_endpoint_line(pts)
    elif method == 'ransac':
        return _correct_with_ransac(pts)
    else:
        return _project_to_endpoint_line(pts)


def _project_to_endpoint_line(pts: np.ndarray) -> np.ndarray:
    """
    将所有点投影到端点连线上。
    Project all points onto the line formed by endpoints.

    保留端点位置，中间点在端点连线上均匀分布。

    参数:
        pts: N×2 原始点阵

    返回:
        projected: N×2 矫正后点阵
    """
    start, end = find_endpoints(pts)
    vec = end - start
    line_len = np.linalg.norm(vec)

    if line_len < 1e-6:
        return pts.copy()

    # 沿端点连线进行均匀插值
    corrected = np.zeros_like(pts)
    corrected[0] = start
    corrected[-1] = end

    for i in range(1, len(pts) - 1):
        t = i / (len(pts) - 1)  # 参数化位置 [0, 1]
        corrected[i] = start + t * vec

    return corrected


def _correct_wavy_line(
    pts: np.ndarray,
    analysis: Dict,
    smooth_alpha: float = 0.3,
) -> np.ndarray:
    """
    波浪线矫正：投影 + 自适应平滑过渡。
    Wavy line correction: projection + adaptive smoothing.

    在端点连线上对每个点投影，然后使用偏离度加权混合，
    使得波浪部分得到矫正，小波动保持自然。

    参数:
        pts:         N×2 原始点阵
        analysis:    分析结果 dict
        smooth_alpha: 混合系数，0→纯直线，1→保持原始

    返回:
        corrected: N×2 矫正后点阵
    """
    n = len(pts)
    if n < 3:
        return pts.copy()

    start, end = find_endpoints(pts)
    vec = end - start
    line_len = np.linalg.norm(vec)

    if line_len < 1e-6:
        return pts.copy()

    deviations = analysis.get('deviations', np.zeros(n))
    if len(deviations) != n:
        deviations = np.zeros(n)

    corrected = pts.copy()

    # 权重生成：端点为 1（保留原始），中间逐渐降低
    # 中间区域的权重由 curvature 大小决定
    curvatures = analysis.get('curvatures', np.zeros(n))
    if len(curvatures) != n:
        curvatures = np.zeros(n)

    # 归一化曲率作为权重
    curv_norm = curvatures.copy()
    c_max = np.max(curv_norm) if np.max(curv_norm) > 0 else 1.0
    curv_norm = curv_norm / c_max

    for i in range(1, n - 1):
        t = i / (n - 1)

        # 端点权重（高斯型）
        endpoint_weight = np.exp(-40 * (t * (1 - t)))  # 两端大，中间小

        # 曲率权重：曲率大 → 矫正力度大（权重小）
        curvature_weight = 1.0 - curv_norm[i] * (1 - smooth_alpha)

        # 综合权重：离端点近时保留原始，曲率大时矫正
        w = max(endpoint_weight, curvature_weight)
        w = np.clip(w, 0, 1)

        # 投影点
        proj = start + t * vec

        # 混合
        corrected[i] = pts[i] * w + proj * (1 - w)

    return corrected


def _correct_curved_line(
    pts: np.ndarray,
    analysis: Dict,
    smooth_alpha: float = 0.3,
) -> np.ndarray:
    """
    弯曲线条矫正：分段线性化。
    Curved line correction: piecewise linearization.

    将线条分成多段，每段独立做端点连线的投影，然后拼接。
    这样可以在保留大致形状的同时减少弯曲幅度。

    参数:
        pts:         N×2 原始点阵
        analysis:    分析结果
        smooth_alpha: 平滑系数

    返回:
        corrected: N×2 矫正后点阵
    """
    n = len(pts)
    if n < 6:
        return _project_to_endpoint_line(pts)

    # 将线条分成 3 段（按长度比例）
    n_segments = 3
    segment_size = n // n_segments
    corrected = pts.copy()

    for seg in range(n_segments):
        seg_start = seg * segment_size
        seg_end = (seg + 1) * segment_size if seg < n_segments - 1 else n

        seg_pts = pts[seg_start:seg_end]
        if len(seg_pts) < 3:
            continue

        # 对每段分别做投影矫正
        s_start, s_end = seg_pts[0], seg_pts[-1]
        s_vec = s_end - s_start
        s_len = np.linalg.norm(s_vec)
        if s_len < 1e-6:
            continue

        for j in range(1, len(seg_pts) - 1):
            t_local = j / (len(seg_pts) - 1)

            # 端点权重
            endpoint_w = np.exp(-8 * (t_local * (1 - t_local)))
            w = np.clip(endpoint_w, smooth_alpha, 1.0)

            proj = s_start + t_local * s_vec
            idx = seg_start + j
            corrected[idx] = pts[idx] * w + proj * (1 - w)

    # 确保端点不动
    corrected[0] = pts[0]
    corrected[-1] = pts[-1]

    return corrected


def _correct_with_ransac(pts: np.ndarray) -> Optional[np.ndarray]:
    """
    使用 RANSAC 拟合直线后矫正（抗局部扭曲）。
    RANSAC-based correction (robust to local distortions).

    参数:
        pts: N×2 点阵

    返回:
        corrected: N×2 矫正后点阵，或 None（拟合失败）
    """
    result = fit_line_ransac(pts)
    if result is None:
        return _project_to_endpoint_line(pts)

    k, b = result['k'], result['b']
    start, end = find_endpoints(pts)

    corrected = pts.copy()

    for i in range(len(pts)):
        x, y = pts[i]

        if k == float('inf'):
            # 垂直线
            proj_x = b
            proj_y = y
        else:
            # 点到直线的垂直投影
            c = -k * x + y
            proj_x = (x - k * c) / (1 + k * k)
            proj_y = (k * proj_x + b) if k != float('inf') else b

        # 混合：端点保留，中间用 RANSAC 投影
        t = i / (len(pts) - 1) if len(pts) > 1 else 0
        w = np.exp(-10 * (t * (1 - t)))
        w = np.clip(w, 0.1, 1.0)
        corrected[i] = pts[i] * w + np.array([proj_x, proj_y]) * (1 - w)

    corrected[0] = start
    corrected[-1] = end
    return corrected


# ============================================================
#  3. 图像级矫正 / Image-level Correction
# ============================================================

def correct_image(
    image: np.ndarray,
    binary: np.ndarray,
    line_results: List[Dict],
    correct_method: str = 'adaptive',
    draw_original: bool = True,
    draw_corrected: bool = True,
    line_color: Tuple[int, int, int] = (0, 0, 0),
    line_thickness: int = 2,
    background_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """
    在图像上绘制矫正后的所有线条。
    Draw all corrected lines onto an image.

    参数:
        image:            原始图像（BGR），作为底图
        binary:           二值图，用于确定绘制哪些像素
        line_results:     detect_and_analyze() 返回的结果列表
        correct_method:   矫正方法
        draw_original:    是否同时保留原始线条（半透明或灰色）
        draw_corrected:   是否绘制矫正后的线条
        line_color:       矫正线条颜色
        line_thickness:   线条绘制宽度
        background_color: 背景颜色（若 image 为 None 时使用）

    返回:
        output: 绘制了矫正结果的图像
    """
    h, w = binary.shape[:2]

    if image is not None:
        output = image.copy()
        if len(output.shape) == 2:
            output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
    else:
        output = np.full((h, w, 3), background_color, dtype=np.uint8)

    # 可选：保留原始线条（灰色/浅色）
    if draw_original:
        for result in line_results:
            pts = result['points']
            if len(pts) < 2:
                continue
            pts_int = pts.reshape(-1, 1, 2).astype(np.int32)
            cv2.polylines(output, [pts_int], isClosed=False,
                          color=(180, 180, 180), thickness=line_thickness)

    # 绘制矫正后的线条
    if draw_corrected:
        for result in line_results:
            pts = result['points']
            analysis = result['analysis']

            corrected_pts = correct_line(pts, analysis, method=correct_method)
            if corrected_pts is None:
                # 直的不需要矫正，但仍然渲染
                corrected_pts = pts

            if len(corrected_pts) < 2:
                continue

            pts_int = corrected_pts.reshape(-1, 1, 2).astype(np.int32)
            cv2.polylines(output, [pts_int], isClosed=False,
                          color=line_color, thickness=line_thickness)

    return output


def correct_image_advanced(
    image: np.ndarray,
    binary: np.ndarray,
    line_results: List[Dict],
    correct_method: str = 'adaptive',
    line_color: Tuple[int, int, int] = (0, 0, 0),
    line_thickness: Optional[int] = None,
) -> np.ndarray:
    """
    高级图像矫正：在原始图像基础上，仅替换波浪线条部分，
    保留原图中所有非线条区域不变（如文字、图案）。

    参数:
        image:          原始图像（BGR）
        binary:         二值图
        line_results:   分析结果
        correct_method: 矫正方法
        line_color:     输出线条颜色
        line_thickness: 输出线宽（None → 自动估算）

    返回:
        output: 仅线条被矫正，其他区域保持不变
    """
    h, w = binary.shape[:2]
    if len(image.shape) == 2:
        image_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image_bgr = image.copy()

    output = image_bgr.copy()

    # 自动估算线宽
    if line_thickness is None:
        from utils import estimate_line_width
        try:
            line_thickness = max(1, int(round(estimate_line_width(binary))))
        except Exception:
            line_thickness = 2

    for result in line_results:
        pts = result['points']
        analysis = result['analysis']

        # 只对非直线进行矫正
        if analysis['type'] == 'straight':
            continue

        corrected_pts = correct_line(pts, analysis, method=correct_method)
        if corrected_pts is None:
            continue

        # 在原始图像上绘制矫正后的线条
        pts_int = corrected_pts.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(output, [pts_int], isClosed=False,
                      color=line_color, thickness=line_thickness)

    return output


# ============================================================
#  4. 结果统计 / Result Statistics
# ============================================================

def summarize_correction(line_results: List[Dict]) -> Dict:
    """
    统计全图中各类线条的数量和矫正情况。
    Summarize the line types and correction statistics.

    参数:
        line_results: detect_and_analyze() 返回值

    返回:
        summary dict: 包含各类型计数、平均偏离度等
    """
    total = len(line_results)
    if total == 0:
        return {
            'total_lines': 0, 'straight': 0, 'wavy': 0,
            'curved': 0, 'unknown': 0,
            'avg_deviation': 0.0, 'max_deviation': 0.0,
            'corrected_count': 0,
        }

    types = [r['analysis']['type'] for r in line_results]
    deviations = [r['analysis']['max_deviation'] for r in line_results]

    return {
        'total_lines': total,
        'straight': types.count('straight'),
        'wavy': types.count('wavy'),
        'curved': types.count('curved'),
        'unknown': types.count('unknown'),
        'avg_deviation': float(np.mean(deviations)),
        'max_deviation': float(np.max(deviations)),
        'corrected_count': total - types.count('straight'),
    }
