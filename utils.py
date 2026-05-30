"""
utils.py — 图像预处理与通用工具函数
Image Preprocessing & Utility Functions
=========================================
核心功能：
  - 图像加载与格式转换（彩色/灰度/二值）
  - 去噪、边缘检测、形态学操作
  - 线条骨架化（thinning / skeletonization）
  - 可视化与结果输出辅助
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List


# ============================================================
#  1. 图像加载 / Image Loading
# ============================================================

def load_image(path: str, grayscale: bool = False) -> np.ndarray:
    """
    从文件加载图像。
    Load an image from file.

    参数:
        path: 图像文件路径
        grayscale: True → 以灰度模式加载；False → 保持原通道

    返回:
        img: numpy.ndarray, dtype=uint8
    """
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(path, flag)
    if img is None:
        raise FileNotFoundError(f"无法读取图像文件 / Cannot read image: {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """转为灰度图 / Convert to grayscale."""
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_binary(img: np.ndarray, thresh: int = 127, method: str = "otsu") -> np.ndarray:
    """
    灰度图 → 二值图 (0/255)。
    Grayscale → binary image.

    参数:
        img: 灰度图
        thresh: 固定阈值（method='fixed' 时使用）
        method: 'otsu' | 'adaptive' | 'fixed'

    返回:
        binary: uint8 二值图（0 背景，255 前景）
    """
    gray = to_grayscale(img)
    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
    else:  # fixed
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return binary


# ============================================================
#  2. 预处理管线 / Preprocessing Pipeline
# ============================================================

def preprocess(
    img: np.ndarray,
    blur_size: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    morph_size: int = 3,
    invert: bool = False,
) -> np.ndarray:
    """
    完整预处理管线：去噪 → 边缘检测 → 形态学闭合。
    Full preprocessing pipeline: denoise → edge detection → morphological close.

    输出: 白线（前景=255）黑底（背景=0），可直接用于轮廓检测和骨架化。
    Output: white lines (foreground=255) on black background (0), ready for contour detection.

    参数:
        img:        输入图像（彩色或灰度）
        blur_size:  Gaussian 模糊核大小（奇数）
        canny_low:   Canny 低阈值
        canny_high:  Canny 高阈值
        morph_size:  形态学核大小
        invert:      True → 反转（黑线白底）；默认 False = 白线黑底

    返回:
        edges: 处理后的边缘/二值图
    """
    gray = to_grayscale(img)

    # 高斯去噪
    blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)

    # Canny 边缘检测
    edges = cv2.Canny(blurred, canny_low, canny_high)

    # 形态学闭合 → 连接断裂的线条
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    if invert:
        edges = cv2.bitwise_not(edges)  # 白线黑底 → 黑线白底，便于轮廓检测

    return edges


def skeletonize(binary: np.ndarray) -> np.ndarray:
    """
    用 Zhang-Suen 细化算法将二值线条骨架化至 1 像素宽。
    Skeletonize binary lines to 1-pixel width using Zhang-Suen thinning.

    参数:
        binary: 二值图（前景=255, 背景=0）

    返回:
        skeleton: 单像素宽线条骨架
    """
    skeleton = np.zeros(binary.shape, dtype=np.uint8)
    img = binary.copy().astype(np.int32)
    img[img > 0] = 1  # 归一化到 {0,1}

    changed = True
    while changed:
        changed = False
        # 子迭代 1
        marker = np.zeros_like(img)
        for i in range(1, img.shape[0] - 1):
            for j in range(1, img.shape[1] - 1):
                if img[i, j] != 1:
                    continue
                p = _get_zhang_suen_neighbors(img, i, j)
                B = sum(p) - 1  # 前景邻居数
                if B < 2 or B > 6:
                    continue
                A = _count_0_1_transitions(p)
                if A != 1:
                    continue
                if p[0] * p[2] * p[4] == 0 and p[2] * p[4] * p[6] == 0:
                    marker[i, j] = 1
        if np.any(marker):
            changed = True
            img[marker == 1] = 0

        # 子迭代 2
        marker = np.zeros_like(img)
        for i in range(1, img.shape[0] - 1):
            for j in range(1, img.shape[1] - 1):
                if img[i, j] != 1:
                    continue
                p = _get_zhang_suen_neighbors(img, i, j)
                B = sum(p) - 1
                if B < 2 or B > 6:
                    continue
                A = _count_0_1_transitions(p)
                if A != 1:
                    continue
                if p[0] * p[4] * p[6] == 0 and p[0] * p[2] * p[6] == 0:
                    marker[i, j] = 1
        if np.any(marker):
            changed = True
            img[marker == 1] = 0

    skeleton[img == 1] = 255
    return skeleton


def _get_zhang_suen_neighbors(img: np.ndarray, i: int, j: int) -> list:
    """获取 Zhang-Suen 8-邻域（有序）。"""
    return [
        img[i, j+1], img[i-1, j+1], img[i-1, j], img[i-1, j-1],
        img[i, j-1], img[i+1, j-1], img[i+1, j], img[i+1, j+1],
        img[i, j+1],  # P9 = P1（便于循环）
    ]


def _count_0_1_transitions(p: list) -> int:
    """统计有序邻域中 0→1 跳变次数。"""
    cnt = 0
    for k in range(8):
        if p[k] == 0 and p[k+1] == 1:
            cnt += 1
    return cnt


# ============================================================
#  3. 可视化辅助 / Visualization Helpers
# ============================================================

def draw_lines(
    image: np.ndarray,
    lines: List[np.ndarray],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    show_points: bool = False,
) -> np.ndarray:
    """
    在图像上绘制检测到的线条轮廓。
    Draw detected line contours on image.

    参数:
        image:       输入图像（BGR）
        lines:       线条点集列表，每个是 N×2 点阵
        color:       BGR 颜色
        thickness:   线宽
        show_points: 是否同时绘制每个点

    返回:
        overlay: 绘制后的图像
    """
    overlay = image.copy()
    if len(image.shape) == 2:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)

    for pts in lines:
        if len(pts) < 2:
            continue
        pts_int = pts.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(overlay, [pts_int], isClosed=False, color=color, thickness=thickness)
        if show_points:
            for p in pts:
                cv2.circle(overlay, tuple(p.astype(int)), 1, (0, 0, 255), -1)

    return overlay


def create_result_overlay(
    original: np.ndarray,
    corrected: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    将矫正结果半透明叠加在原图上，方便对比。
    Overlay corrected result on original for comparison.

    参数:
        original:  原始图像（BGR）
        corrected: 矫正后图像（BGR）
        alpha:     原始图像透明度

    返回:
        overlay: 叠加图像
    """
    if len(original.shape) == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    if len(corrected.shape) == 2:
        corrected = cv2.cvtColor(corrected, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(original, alpha, corrected, 1 - alpha, 0)


def make_comparison_grid(
    original: np.ndarray,
    result: np.ndarray,
    corrected_only: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    拼接对比图：原图 | 矫正结果 | 差异叠加。
    Create side-by-side comparison: original | result | overlay.

    参数:
        original:      原始图
        result:        最终输出图
        corrected_only: 仅含矫正线条的图（可选）

    返回:
        grid: 水平拼接的大图
    """
    if len(original.shape) == 2:
        orig_vis = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    else:
        orig_vis = original.copy()

    if len(result.shape) == 2:
        res_vis = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    else:
        res_vis = result.copy()

    # 标注文字
    cv2.putText(orig_vis, "Original", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(res_vis, "Corrected", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if corrected_only is not None:
        if len(corrected_only.shape) == 2:
            corr_vis = cv2.cvtColor(corrected_only, cv2.COLOR_GRAY2BGR)
        else:
            corr_vis = corrected_only.copy()
        cv2.putText(corr_vis, "Overlay", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        # 统一高度
        h = max(orig_vis.shape[0], res_vis.shape[0], corr_vis.shape[0])
        for arr in [orig_vis, res_vis, corr_vis]:
            if arr.shape[0] < h:
                pad = np.zeros((h - arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
                arr = np.vstack([arr, pad])
        grid = np.hstack([orig_vis, res_vis, corr_vis])
    else:
        overlay = create_result_overlay(orig_vis, res_vis)
        cv2.putText(overlay, "Overlay", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        h = max(orig_vis.shape[0], res_vis.shape[0], overlay.shape[0])
        for arr in [orig_vis, res_vis, overlay]:
            if arr.shape[0] < h:
                pad = np.zeros((h - arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
                arr = np.vstack([arr, pad])
        grid = np.hstack([orig_vis, res_vis, overlay])

    return grid


# ============================================================
#  4. 绿色激光线检测 / Green Laser Line Detection
# ============================================================

# ============================================================
#  4. 绿色激光线检测 / Green Laser Line Detection
# ============================================================

def detect_green_laser(
    image: np.ndarray,
    method: str = "auto",
    green_diff_threshold: int = 12,
    h_low: int = 35,
    h_high: int = 90,
    s_low: int = 40,
    v_low: int = 80,
    denoise_kernel: int = 3,
    close_kernel: int = 5,
    min_line_area: int = 50,
) -> np.ndarray:
    """
    检测绿色激光线：结合颜色亮度差与 HSV 的双重检测。
    Detect green laser lines using G-max(R,B) difference and HSV filtering.

    核心原理 / Core Principle:
      绿色激光在图像上呈现为 G 通道显著高于 R/B 通道的亮线。
      因此使用 G - max(R, B) 差值作为主要检测手段，比纯 HSV 更鲁棒。

    参数:
        image:               BGR 彩色图像
        method:              检测方法:
          - 'hsv':           纯 HSV 色彩过滤
          - 'green_diff':    G - max(R,B) 差值法（适合大多数场景）
          - 'auto' (default): 先尝试 green_diff，如果结果太少则自动切到 hsv
        green_diff_threshold: G-max(R,B) 差值阈值（5-30，越低越敏感）
        h_low/h_high:        HSV 绿色色调范围
        s_low:               HSV 饱和度下限
        v_low:               HSV 明度下限
        denoise_kernel:       去噪核大小
        close_kernel:         形态学闭合核大小（连接断线）
        min_line_area:        最小连通域面积（过滤噪声）

    返回:
        mask: 二值图，白色（255）= 绿色激光像素
    """
    if len(image.shape) == 2:
        # 灰度图 → 无法用颜色检测，亮度阈值替代
        _, mask = cv2.threshold(image, max(v_low, 100), 255, cv2.THRESH_BINARY)
        return _clean_mask(mask, denoise_kernel, close_kernel, min_line_area)

    if method == "auto":
        # 先尝试 green_diff 方法
        mask = _detect_green_diff(image, green_diff_threshold,
                                  denoise_kernel, close_kernel, min_line_area)
        green_ratio = (mask > 0).mean()
        # 如果结果太少，补充 HSV 方法
        if green_ratio < 0.001:  # < 0.1% 像素
            mask_hsv = _detect_green_hsv(image, h_low, h_high, s_low, v_low,
                                         denoise_kernel, close_kernel, min_line_area)
            # 合并
            mask = cv2.bitwise_or(mask, mask_hsv)
        return mask
    elif method == "green_diff":
        return _detect_green_diff(image, green_diff_threshold,
                                  denoise_kernel, close_kernel, min_line_area)
    else:  # hsv
        return _detect_green_hsv(image, h_low, h_high, s_low, v_low,
                                 denoise_kernel, close_kernel, min_line_area)


def _detect_green_diff(
    image: np.ndarray,
    threshold: int = 12,
    denoise_kernel: int = 3,
    close_kernel: int = 5,
    min_line_area: int = 50,
) -> np.ndarray:
    """
    基于 G - max(R, B) 差值的绿色激光检测。
    Green laser detection via G - max(R, B) difference.

    激光线通常 G >> R 且 G >> B，此方法通过差值阈值直接提取。
    """
    g = image[:, :, 1].astype(np.float32)
    r = image[:, :, 2].astype(np.float32)
    b = image[:, :, 0].astype(np.float32)

    # G - max(R, B) → 正值越大说明越偏向纯绿色
    green_diff = np.clip(g - np.maximum(r, b), 0, 255).astype(np.uint8)

    # 自适应阈值：如果固定阈值结果太少，用 Otsu 自动确定
    _, mask = cv2.threshold(green_diff, threshold, 255, cv2.THRESH_BINARY)

    # 如果固定阈值结果太少，尝试更低的阈值
    if (mask > 0).mean() < 0.0005:
        _, mask = cv2.threshold(green_diff, max(5, threshold // 2), 255, cv2.THRESH_BINARY)

    return _clean_mask(mask, denoise_kernel, close_kernel, min_line_area)


def _detect_green_hsv(
    image: np.ndarray,
    h_low: int = 35,
    h_high: int = 90,
    s_low: int = 40,
    v_low: int = 80,
    denoise_kernel: int = 3,
    close_kernel: int = 5,
    min_line_area: int = 50,
) -> np.ndarray:
    """
    基于 HSV 色彩空间的绿色检测（备选方案）。
    HSV-based green detection (fallback method).
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = np.array([h_low, s_low, v_low])
    upper = np.array([h_high, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    return _clean_mask(mask, denoise_kernel, close_kernel, min_line_area)


def _clean_mask(
    mask: np.ndarray,
    denoise_kernel: int = 3,
    close_kernel: int = 5,
    min_line_area: int = 50,
) -> np.ndarray:
    """
    对二值掩码进行形态学清理和面积过滤。
    Clean binary mask with morphology and area filtering.
    """
    if mask is None or mask.size == 0:
        return mask

    # 开运算去噪
    if denoise_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (denoise_kernel, denoise_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 闭运算连接断线
    if close_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (close_kernel, close_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 面积过滤
    if min_line_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        filtered = np.zeros_like(mask)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= min_line_area:
                filtered[labels == label_id] = 255
        mask = filtered

    return mask


def detect_green_laser_adaptive(
    image: np.ndarray,
    denoise_kernel: int = 3,
    close_kernel: int = 5,
) -> np.ndarray:
    """
    自适应绿色激光检测：自动调整阈值。
    Adaptive green laser detection with auto threshold tuning.

    通过分析图像 G - max(R,B) 差值的百分位分布自动确定最佳阈值。
    适应不同亮度、不同距离的激光线。

    参数:
        image:           BGR 彩色图像
        denoise_kernel:  去噪核大小（默认 3）
        close_kernel:    形态学闭合核大小（默认 5）

    返回:
        mask: 二值绿色激光掩码
    """
    if len(image.shape) == 2:
        return detect_green_laser(image, method="green_diff")

    g = image[:, :, 1].astype(np.float32)
    r = image[:, :, 2].astype(np.float32)
    b = image[:, :, 0].astype(np.float32)
    green_diff = np.clip(g - np.maximum(r, b), 0, 255).astype(np.uint8)

    # 只分析非零差值
    non_zero = green_diff[green_diff > 0]
    if len(non_zero) == 0:
        return np.zeros(image.shape[:2], dtype=np.uint8)

    # 自动阈值：使用 99.5% 分位值（只保留最绿的那部分）
    threshold = max(5, int(np.percentile(non_zero, 99.0)))
    # 但不低于 8，不过于高于 40
    threshold = min(max(threshold, 8), 40)

    return detect_green_laser(
        image,
        method="green_diff",
        green_diff_threshold=threshold,
        denoise_kernel=denoise_kernel,
        close_kernel=close_kernel,
        min_line_area=30,
    )


# ============================================================
#  5. 其他工具 / Miscellaneous Utilities
# ============================================================

def auto_downscale(
    image: np.ndarray,
    max_dim: int = 1200,
) -> Tuple[np.ndarray, float]:
    """
    自动缩小大尺寸图像以提高处理速度。
    Auto-downscale large images for faster processing.

    参数:
        image:  输入图像
        max_dim: 最大边长（像素），超过则缩小

    返回:
        (scaled_image, scale_factor):
          scaled_image:  缩小后的图像
          scale_factor:  缩放因子（缩小后坐标 = 原始坐标 × scale_factor）
    """
    h, w = image.shape[:2]
    current_max = max(h, w)

    if max_dim <= 0 or current_max <= max_dim:
        return image, 1.0

    scale = max_dim / current_max
    new_w = int(w * scale)
    new_h = int(h * scale)
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return scaled, scale


def upscale_points(pts: np.ndarray, scale: float) -> np.ndarray:
    """
    将缩小图像上的坐标映射回原始图像坐标。
    Map coordinates from downscaled image back to original.

    参数:
        pts:   N×2 点阵（缩小后的坐标）
        scale: 原始缩放因子

    返回:
        original_pts: 原始坐标的点阵
    """
    if abs(scale - 1.0) < 1e-6:
        return pts
    return pts / scale


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    将无顺序的二维点集按最近邻原则排序为有序路径。
    Order a set of 2D points into a continuous path by nearest neighbor.

    参数:
        pts: N×2 点阵

    返回:
        ordered: 排序后的 N×2 点阵
    """
    if len(pts) < 3:
        return pts

    pts = pts.copy().astype(np.float32)
    ordered = [pts[0]]
    remaining = list(range(1, len(pts)))

    while remaining:
        last = ordered[-1]
        dists = np.linalg.norm(pts[remaining] - last, axis=1)
        nearest_idx = remaining.pop(np.argmin(dists))
        ordered.append(pts[nearest_idx])

    return np.array(ordered, dtype=np.float32)


def resample_contour(pts: np.ndarray, n_points: int = 200) -> np.ndarray:
    """
    对轮廓点进行等间距重采样，确保每根线有相同数量的采样点。
    Resample contour points at uniform intervals.

    参数:
        pts:      N×2 点阵
        n_points: 目标采样点数

    返回:
        resampled: n_points × 2 均匀采样点
    """
    if len(pts) < 2:
        return pts

    # 计算累积弧长
    deltas = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(deltas, axis=1)
    cum_lengths = np.concatenate([[0], np.cumsum(seg_lengths)])
    total_length = cum_lengths[-1]

    if total_length == 0:
        return np.tile(pts[0], (n_points, 1))

    # 等间距插值
    uniform = np.linspace(0, total_length, n_points)
    resampled = np.zeros((n_points, 2), dtype=np.float32)

    for i in range(2):  # x, y
        resampled[:, i] = np.interp(uniform, cum_lengths, pts[:, i])

    return resampled


def estimate_line_width(binary: np.ndarray) -> float:
    """
    估算二值图像中线条的平均宽度（像素）。
    Estimate average line width (pixels) in a binary image.

    参数:
        binary: 二值图

    返回:
        width: 平均线宽（像素）
    """
    # 骨架 vs 原图 → 距离变换估算
    skel = skeletonize(binary)
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    line_pixels = dist[skel > 0]
    if len(line_pixels) == 0:
        return 1.0
    # 距离变换值 = 到最近背景的距离，线宽 ≈ 2×平均距离
    return float(2.0 * np.mean(line_pixels))
