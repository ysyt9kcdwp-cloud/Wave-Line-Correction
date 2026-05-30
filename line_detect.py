"""
line_detect.py — 线条识别与弯曲度检测核心模块
Line Detection & Curvature Analysis Core Module
=================================================
核心功能：
  - 基于轮廓的线条检测（支持各种线型）
  - 快速轮廓检测（不依赖骨架化，适合大图）
  - 线条弯曲度/波浪度自动判定
  - 线条方向分类（水平/垂直/对角）
  - 2横2竖四线检测模式
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from utils import skeletonize, resample_contour


# ============================================================
#  1. 基于轮廓的线条检测 / Contour-based Line Detection
# ============================================================

def detect_lines_contour(
    binary: np.ndarray,
    min_length: int = 50,
    max_width: int = 20,
    min_aspect_ratio: float = 3.0,
    min_area: int = 30,
) -> List[np.ndarray]:
    """
    通过轮廓分析检测图像中的线条（使用骨架化）。
    Detect lines in a binary image via contour analysis (with skeletonization).

    适合高精度检测。速度较慢，建议用于小图（<1000px）。

    参数:
        binary:           二值图像（前景=255，背景=0）
        min_length:       轮廓最小点数（过滤噪声）
        max_width:        最大线宽（过滤区域块）
        min_aspect_ratio: 最小长宽比
        min_area:         最小轮廓面积

    返回:
        lines: 列表，每个元素为 N×2 的点阵（有序线条轮廓）
    """
    # 骨架化 → 单像素宽线条
    skel = skeletonize(binary)
    skel_uint8 = np.uint8(skel)

    # 查找连通组件
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        skel_uint8, connectivity=8
    )

    lines = []
    for label_id in range(1, num_labels):
        area = stats[label_id, cv2.CC_STAT_AREA]
        if area < min_area:
            continue

        ys, xs = np.where(labels == label_id)
        if len(xs) < min_length:
            continue

        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        w = x_max - x_min + 1
        h = y_max - y_min + 1
        diag = np.sqrt(w**2 + h**2)
        aspect = diag / max(min(w, h), 1)
        if aspect < min_aspect_ratio:
            continue

        est_width = len(xs) / max(diag, 1)
        if est_width > max_width:
            continue

        pts = np.column_stack([xs, ys]).astype(np.float32)
        pts = _order_contour_points(pts)
        lines.append(pts)

    return lines


def detect_lines_fast(
    binary: np.ndarray,
    min_length: int = 50,
    epsilon: float = 2.0,
) -> List[np.ndarray]:
    """
    快速线条检测：直接在二值图上找轮廓，不骨架化。
    Fast line detection: find contours directly on binary mask, no skeletonization.

    适合大图和速度优先的场景。先用轮廓近似简化点集，再过滤。
    速度比 detect_lines_contour 快 10-100 倍。

    参数:
        binary:     二值图（前景=255）
        min_length: 最小轮廓点数
        epsilon:    Douglas-Peucker 近似精度（越大 ≈ 点越少）

    返回:
        lines: 点阵列表，每个为 N×2
    """
    # 直接找轮廓（比骨架化快很多）
    contours, _ = cv2.findContours(
        binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    lines = []
    for c in contours:
        # Douglas-Peucker 简化
        peri = cv2.arcLength(c, closed=False)
        if peri < min_length:
            continue
        approx = cv2.approxPolyDP(c, epsilon * peri / 100, closed=False)

        pts = approx.squeeze().astype(np.float32)
        if pts.ndim != 2 or pts.shape[0] < 2:
            continue
        if pts.shape[0] < min_length // 5:
            continue

        # 端点检查：线应该比它的宽长很多
        x, y, w, h = cv2.boundingRect(c)
        diag = np.sqrt(w**2 + h**2)
        if diag < min_length * 0.3:
            continue

        lines.append(pts)

    return lines


def detect_lines_hough(
    edge_image: np.ndarray,
    rho: float = 1.0,
    theta: float = np.pi / 180,
    threshold: int = 80,
    min_line_length: int = 50,
    max_line_gap: int = 10,
) -> List[np.ndarray]:
    """
    基于累积概率 Hough 变换检测直线段。
    Detect line segments using probabilistic Hough Line Transform.

    适合检测较直的线条；波浪线会被拆分成多段短线。

    参数:
        edge_image:     边缘检测后的二值图
        rho:            Hough 累加器的距离分辨率（像素）
        theta:          Hough 累加器的角度分辨率（弧度）
        threshold:      累加器阈值（越高 → 线段越少越长）
        min_line_length: 最小线段长度（像素）
        max_line_gap:   同一线路上点之间的最大允许间隙（像素）

    返回:
        segments: 每个线段为 4 元素数组 [x1, y1, x2, y2] 或 N×2 点阵
    """
    lines = cv2.HoughLinesP(
        edge_image,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    if lines is None:
        return []

    segments = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        segments.append(np.array([[x1, y1], [x2, y2]], dtype=np.float32))

    return segments


def detect_lines_lsd(image: np.ndarray) -> List[np.ndarray]:
    """
    使用 LSD (Line Segment Detector) 检测线段。
    Line Segment Detection using LSD.

    参数:
        image: 灰度图

    返回:
        segments: 每个线段为 N×2 点阵
    """
    gray = image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines, _, _, _ = lsd.detect(gray)

    if lines is None:
        return []

    segments = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        segments.append(np.array([[x1, y1], [x2, y2]], dtype=np.float32))

    return segments


# ============================================================
#  2. 线条方向分类 / Line Orientation Classification
# ============================================================

def classify_line_orientation(
    pts: np.ndarray,
    horizontal_angle_threshold: float = 30.0,
) -> str:
    """
    判断线条方向：水平 | 垂直 | 对角。
    Classify line orientation: horizontal | vertical | diagonal.

    通过计算线条包围盒的宽高比来分类，比端点角度更鲁棒。
    同时参考端点连线角度。

    参数:
        pts:                       N×2 点阵
        horizontal_angle_threshold: 水平/垂直判定阈值（度），默认 30°

    返回:
        'horizontal' | 'vertical' | 'diagonal'
    """
    if len(pts) < 2:
        return 'diagonal'

    # 方法1：包围盒宽高比
    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    bb_w = x_max - x_min
    bb_h = y_max - y_min
    bb_diag = np.sqrt(bb_w**2 + bb_h**2)

    if bb_diag < 10:  # 太短，无法判断方向
        return 'diagonal'

    # 方法2：端点角度
    start, end = pts[0], pts[-1]
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if abs(dx) < 1e-6:
        angle = 90.0
    else:
        angle = abs(np.degrees(np.arctan(dy / dx)))

    # 综合判断：包围盒宽高比 + 角度
    # 如果宽 >> 高，极可能是水平线
    if bb_w > bb_h * 3:
        return 'horizontal'
    # 如果高 >> 宽，极可能是垂直线
    if bb_h > bb_w * 3:
        return 'vertical'

    # 用角度辅助判断
    if angle < horizontal_angle_threshold:
        return 'horizontal'
    elif angle > (90.0 - horizontal_angle_threshold):
        return 'vertical'
    else:
        return 'diagonal'


def compute_line_angle(pts: np.ndarray) -> float:
    """
    计算线条与水平线的夹角（度, 0~180）。
    Compute angle between line and horizontal (degrees, 0~180).

    参数:
        pts: N×2 点阵

    返回:
        angle: 夹角（度），0=水平，90=垂直
    """
    if len(pts) < 2:
        return 0.0

    start, end = pts[0], pts[-1]
    dx = end[0] - start[0]
    dy = end[1] - start[1]

    angle = np.degrees(np.arctan2(dy, dx))
    # 归一化到 [0, 180)
    angle = abs(angle)
    if angle >= 180:
        angle -= 180
    return float(angle)


def compute_line_score(pts: np.ndarray, analysis: Dict) -> float:
    """
    计算线条质量评分（越高越好），用于排序选择最佳线条。
    Compute line quality score for ranking.

    评分规则:
      - 轮廓总弧长越长越高
      - 越直越高
      - 偏离越大分越低
      - 过短的线条直接给 0 分（过滤噪声）

    参数:
        pts:      N×2 点阵
        analysis: analyze_line_waviness() 的分析结果

    返回:
        score: 质量评分（0~1000）
    """
    if len(pts) < 5:
        return 0

    # 使用总弧长（累积轮廓长度），比端点距离更准确
    deltas = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(deltas, axis=1)
    arc_length = np.sum(seg_lengths)

    # 太短 → 噪声
    if arc_length < 30:
        return 0

    # 包围盒大小也要够
    xmin, xmax = pts[:, 0].min(), pts[:, 0].max()
    ymin, ymax = pts[:, 1].min(), pts[:, 1].max()
    bb_w = xmax - xmin
    bb_h = ymax - ymin
    if bb_w < 5 and bb_h < 5:
        return 0

    max_dev = analysis.get('max_deviation', 999)
    line_type = analysis.get('type', 'unknown')

    # 偏离太大 → 这不像是线条，而是大面积色块边缘
    if max_dev > 100:
        # 笔直分剧烈衰减
        straight_score = max(0, 400 - max_dev * 10)
    else:
        straight_score = max(0, 400 - max_dev * 3)

    # 长度分（0~600），弧长越长越好
    length_score = min(arc_length / 3, 600)

    score = length_score + straight_score

    # 如果偏离超大（>200），说明根本不是线条，降分
    if max_dev > 200:
        score *= 0.2
    elif max_dev > 100:
        score *= 0.5

    return score


def select_lines_by_direction(
    line_results: List[Dict],
    n_horizontal: int = 2,
    n_vertical: int = 2,
    max_deviation_filter: float = 200.0,
) -> List[Dict]:
    """
    从检测结果中选出最佳的 N 横 N 竖线条。
    Select top N horizontal and N vertical lines from results.

    先按方向分类，再按质量评分排序，各取前 N 条。

    参数:
        line_results:         detect_and_analyze() 的返回值列表
        n_horizontal:         需要的最多水平线数量
        n_vertical:           需要的最多垂直线数量
        max_deviation_filter: 最大允许偏离（过滤大面积杂色），默认 200px

    返回:
        selected: 挑选后的列表，每项额外包含 'orientation' 字段
    """
    horizontals = []
    verticals = []
    diagonals = []

    for r in line_results:
        pts = r['points']
        analysis = r['analysis']
        max_dev = analysis.get('max_deviation', 999)

        # 偏离过大的直接排除（不是线条，是大面积色块边缘）
        if max_dev > max_deviation_filter:
            continue

        orientation = classify_line_orientation(pts)
        score = compute_line_score(pts, analysis)

        r_with_score = dict(r)
        r_with_score['orientation'] = orientation
        r_with_score['score'] = score

        if orientation == 'horizontal':
            horizontals.append(r_with_score)
        elif orientation == 'vertical':
            verticals.append(r_with_score)
        else:
            diagonals.append(r_with_score)

    # 按评分排序（降序）
    horizontals.sort(key=lambda x: x['score'], reverse=True)
    verticals.sort(key=lambda x: x['score'], reverse=True)

    selected = []
    selected.extend(horizontals[:n_horizontal])
    selected.extend(verticals[:n_vertical])

    # 如果横/竖不够，用对角补
    if len(selected) < n_horizontal + n_vertical:
        diagonals.sort(key=lambda x: x['score'], reverse=True)
        need = n_horizontal + n_vertical - len(selected)
        selected.extend(diagonals[:need])

    return selected


# ============================================================
#  3. 线条端点提取 / Line Endpoint Extraction
# ============================================================

def find_endpoints(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    查找线条轮廓的两个端点。
    Find the two endpoints of a line contour.

    参数:
        pts: N×2 点阵（有序）

    返回:
        (start, end): 两个端点坐标
    """
    if len(pts) < 2:
        return pts[0], pts[0] if len(pts) > 0 else (np.array([0, 0]), np.array([0, 0]))
    return pts[0], pts[-1]


# ============================================================
#  4. 弯曲度分析 / Curvature Analysis
# ============================================================

def compute_curvature(
    pts: np.ndarray,
    window_size: int = 15,
) -> np.ndarray:
    """
    计算线条上每个点的曲率（Menger 曲率近似）。
    Compute Menger curvature for each point along the line.

    使用三个点（p_{i-w}, p_i, p_{i+w}）的外接圆半径倒数作为曲率近似。
    Curvature ≈ 1 / R, 其中 R 为外接圆半径。

    参数:
        pts:         N×2 点阵（有序）
        window_size: 曲率计算的邻域窗口半宽

    返回:
        curvatures: 长度 N 的曲率数组
    """
    n = len(pts)
    if n < 3:
        return np.zeros(n)

    curvatures = np.zeros(n)

    for i in range(n):
        # 取前一点和后一点
        i_prev = max(0, i - window_size)
        i_next = min(n - 1, i + window_size)

        if i_next - i_prev < 2:
            curvatures[i] = 0.0
            continue

        p1 = pts[i_prev]
        p2 = pts[i]
        p3 = pts[i_next]

        # Menger 曲率: κ = 2 * |det(p2-p1, p3-p1)| / (|p2-p1| * |p3-p1| * |p3-p2|)
        a = np.linalg.norm(p2 - p1)
        b = np.linalg.norm(p3 - p1)
        c = np.linalg.norm(p3 - p2)

        if a * b * c < 1e-8:
            curvatures[i] = 0.0
        else:
            area = abs(np.cross(p2 - p1, p3 - p1))
            curvatures[i] = 2.0 * area / (a * b * c)

    return curvatures


def compute_deviation(
    pts: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """
    计算线条上各点到端点连线的垂直距离（偏离度）。
    Compute perpendicular deviations from the line connecting endpoints.

    这是判断线条是否弯曲的核心指标：
      - 直线 → 所有点接近端点连线
      - 波浪线 → 周期性左右偏离
      - 弯曲 → 持续单向偏离

    参数:
        pts: N×2 点阵

    返回:
        (max_deviation, deviations):
          max_deviation: 最大绝对偏离（像素）
          deviations:    每个点的有符号偏离值
    """
    if len(pts) < 3:
        return 0.0, np.zeros(len(pts))

    start, end = find_endpoints(pts)
    vec = end - start
    line_len = np.linalg.norm(vec)

    if line_len < 1e-6:
        return 0.0, np.zeros(len(pts))

    # 单位方向向量和法向量
    unit_vec = vec / line_len
    normal = np.array([-unit_vec[1], unit_vec[0]])

    # 计算每个点到端点连线的有符号距离
    vecs = pts - start
    deviations = np.dot(vecs, normal)

    max_dev = float(np.max(np.abs(deviations)))

    return max_dev, deviations


def count_wave_cycles(deviations: np.ndarray, min_amplitude: float = 2.0) -> int:
    """
    统计偏离信号中穿越零点的次数 → 估算波浪周期数。
    Count zero-crossings in deviation signal to estimate number of wave cycles.

    参数:
        deviations:    有符号偏离值数组
        min_amplitude: 最小幅值阈值（过滤噪声过零）

    返回:
        n_cycles: 波浪周期数
    """
    if len(deviations) < 3:
        return 0

    # 平滑
    smoothed = _smooth_signal(deviations, window=5)

    # 查找零交叉（需要考虑幅值阈值）
    signs = np.sign(smoothed)
    zero_crossings = 0
    for i in range(1, len(signs)):
        if signs[i] != 0 and signs[i] != signs[i - 1]:
            # 检查交叉两侧的幅值是否超过阈值
            amp = (abs(smoothed[i]) + abs(smoothed[i - 1])) / 2
            if amp >= min_amplitude:
                zero_crossings += 1

    # 每个完整周期有 2 次零交叉 → 周期数 ≈ zero_crossings / 2
    n_cycles = (zero_crossings + 1) // 2
    return n_cycles


def analyze_line_waviness(
    pts: np.ndarray,
    straight_threshold: float = 3.0,
    wavy_threshold: float = 5.0,
    min_cycles: int = 2,
) -> Dict:
    """
    综合分析一根线条的弯曲程度与类型。
    Comprehensive waviness/curvature analysis of a single line.

    参数:
        pts:               N×2 点阵
        straight_threshold: 判定为"直"的最大偏离（像素）
        wavy_threshold:     判定为"波浪"的最小偏离（像素）
        min_cycles:         判定为波浪线所需的最小周期数

    返回:
        result: dict 包含:
          - 'type': 'straight' | 'wavy' | 'curved' | 'unknown'
          - 'max_deviation': 最大偏离（像素）
          - 'n_cycles': 波浪周期数
          - 'curvatures': 每点曲率数组
          - 'deviations': 每点偏离数组
          - 'curvature_mean': 平均曲率
          - 'curvature_std': 曲率标准差
    """
    if len(pts) < 3:
        return {
            'type': 'unknown',
            'max_deviation': 0.0,
            'n_cycles': 0,
            'curvatures': np.array([]),
            'deviations': np.array([]),
            'curvature_mean': 0.0,
            'curvature_std': 0.0,
        }

    # 计算偏离度和曲率
    max_dev, deviations = compute_deviation(pts)
    curvatures = compute_curvature(pts)
    n_cycles = count_wave_cycles(deviations)

    # 分类判定
    if max_dev < straight_threshold:
        line_type = 'straight'
    elif n_cycles >= min_cycles:
        line_type = 'wavy'
    elif max_dev >= straight_threshold:
        line_type = 'curved'
    else:
        line_type = 'unknown'

    return {
        'type': line_type,
        'max_deviation': max_dev,
        'n_cycles': n_cycles,
        'curvatures': curvatures,
        'deviations': deviations,
        'curvature_mean': float(np.mean(curvatures)),
        'curvature_std': float(np.std(curvatures)),
    }


# ============================================================
#  4. 批处理接口 / Batch Detection Interface
# ============================================================

def detect_and_analyze(
    binary: np.ndarray,
    min_length: int = 50,
    straight_threshold: float = 3.0,
    wavy_threshold: float = 5.0,
    fast: bool = False,
) -> List[Dict]:
    """
    在二值图中检测所有线条并对每根进行弯曲分析。
    Detect all lines in a binary image and analyze their curvature.

    返回值可直接传递给 line_correct 模块进行矫正。

    参数:
        binary:             二值图
        min_length:         最小线条长度
        straight_threshold: 直线判定阈值（像素）
        wavy_threshold:     波浪线判定阈值（像素）
        fast:               True → 使用快速检测（不骨架化，快 10-100 倍，适合大图）
                            False → 使用精确检测（骨架化，适合小图）

    返回:
        results: 列表，每项为 dict:
          - 'points': N×2 线条点阵
          - 'analysis': analyze_line_waviness() 返回的 dict
          - 'line_id': 线条编号
    """
    if fast:
        contours = detect_lines_fast(binary, min_length=min_length)
    else:
        contours = detect_lines_contour(binary, min_length=min_length)

    results = []

    for idx, pts in enumerate(contours):
        if len(pts) > 50:
            pts_resampled = resample_contour(pts, min(len(pts), 300))
        else:
            pts_resampled = pts

        analysis = analyze_line_waviness(
            pts_resampled,
            straight_threshold=straight_threshold,
            wavy_threshold=wavy_threshold,
        )

        orientation = classify_line_orientation(pts)
        score = compute_line_score(pts, analysis)

        results.append({
            'points': pts,
            'points_resampled': pts_resampled,
            'analysis': analysis,
            'line_id': idx,
            'orientation': orientation,
            'score': score,
        })

    return results


# ============================================================
#  5. 工具 / Internal Helpers
# ============================================================

def _order_contour_points(pts: np.ndarray) -> np.ndarray:
    """
    将轮廓点按一端到另一端排序（最近邻遍历）。
    Order contour points from one end to the other via nearest neighbor.

    参数:
        pts: N×2 无序点集

    返回:
        ordered: 有序 N×2 点阵
    """
    if len(pts) < 3:
        return pts

    # 找到两个端点：在 8-邻域中只有一个邻居的点
    pts_set = {tuple(p) for p in pts.astype(int)}
    endpoints = []

    for p in pts_set:
        x, y = p
        neighbor_count = sum(
            1 for dx in [-1, 0, 1] for dy in [-1, 0, 1]
            if (dx != 0 or dy != 0) and (x + dx, y + dy) in pts_set
        )
        if neighbor_count <= 1:
            endpoints.append(np.array(p, dtype=np.float32))

    if len(endpoints) < 2:
        # 闭合轮廓：随便取一点
        endpoints = [pts[0].copy(), pts[-1].copy()]

    # 从一个端点开始遍历
    ordered = [endpoints[0]]
    remaining = set(tuple(p) for p in pts.astype(int))
    remaining.discard(tuple(endpoints[0].astype(int)))

    while remaining:
        last = ordered[-1]
        # 找最近的相邻点
        best_dist = float('inf')
        best_pt = None
        for r in remaining:
            d = np.linalg.norm(np.array(r, dtype=np.float32) - last)
            if d < best_dist:
                best_dist = d
                best_pt = r
        if best_pt is None:
            break
        ordered.append(np.array(best_pt, dtype=np.float32))
        remaining.remove(best_pt)

    return np.array(ordered)


def _smooth_signal(signal: np.ndarray, window: int = 5) -> np.ndarray:
    """简单移动平均平滑 / Simple moving average smoothing."""
    if window < 2:
        return signal
    kernel = np.ones(window) / window
    return np.convolve(signal, kernel, mode='same')
