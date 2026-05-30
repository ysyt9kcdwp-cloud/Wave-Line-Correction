"""
main.py — 波浪/弯曲线条识别与矫正项目入口
============================================
Wave/Curved Line Detection & Correction — Entry Point

功能 / Features:
  1. 从图像/摄像头/视频检测波浪弯曲的线条（支持普通线条和绿色激光线）
  2. 自动判定线条类型（直线/波浪/弯曲）
  3. 将波浪弯曲线条矫正为标准直线
  4. 保留线条原始起止位置
  5. 四线模式：自动识别两横两竖激光线 ⭐
  6. 自动缩小大图，处理速度大幅优化 ⭐

绿色激光专用模式 / Green Laser Mode:
  --laser           使用 HSV + G-max(R,B) 提取绿色激光线
  --laser-adaptive  自动适配绿色激光阈值

四线模式 / Four Lines Mode:
  --four-lines      自动识别两横两竖共四条激光线，矫正输出

用法 / Usage:
  python main.py --image <path> --laser --four-lines      # 2横2竖激光线识别
  python main.py --image <path> --laser --viz              # 绿激光检测可视化
  python main.py --batch <folder> --laser --four-lines     # 批量四线检测
  python main.py --webcam --laser                          # 实时绿激光检测
"""

import argparse
import os
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from utils import (
    load_image, to_grayscale, to_binary, preprocess,
    skeletonize, draw_lines, create_result_overlay,
    make_comparison_grid,
    detect_green_laser, detect_green_laser_adaptive,
    auto_downscale, upscale_points,
)
from line_detect import (
    detect_lines_contour, detect_and_analyze,
    analyze_line_waviness, classify_line_orientation,
    select_lines_by_direction,
)
from line_correct import (
    correct_line, correct_image, correct_image_advanced,
    summarize_correction,
)


# ============================================================
#  1. 核心处理管线 / Core Processing Pipeline
# ============================================================

def process_image(
    image: np.ndarray,
    preprocess_method: str = "canny",
    blur_size: int = 5,
    canny_low: int = 50,
    canny_high: int = 150,
    min_line_length: int = 50,
    straight_threshold: float = 3.0,
    correct_method: str = "adaptive",
    draw_original: bool = True,
    draw_corrected: bool = True,
    line_color: Tuple[int, int, int] = (0, 0, 0),
    background_color: Tuple[int, int, int] = (255, 255, 255),
    invert_binary: bool = False,
    fast_mode: bool = True,
    max_dim: int = 1200,
    four_lines: bool = False,
) -> dict:
    """
    通用线条检测管线（自动缩小大图）。
    General line detection pipeline with auto-downscaling.

    参数:
        image:              输入图像（BGR 或灰度）
        preprocess_method:  预处理方式
        blur_size:          高斯模糊核大小
        canny_low:          Canny 低阈值
        canny_high:         Canny 高阈值
        min_line_length:    最小线条长度
        straight_threshold: 直线判定阈值
        correct_method:     矫正方法
        draw_original:      保留原线条
        draw_corrected:     绘制矫正线条
        line_color:         矫正线条颜色
        background_color:   背景色
        invert_binary:      反转二值图
        fast_mode:          快速模式（跳过骨架化，快 10-100 倍）
        max_dim:            最大边长（超过则自动缩小）
        four_lines:         四线模式（只选 2 横 2 竖）

    返回:
        result dict
    """
    t_start = time.time()

    # ── 缩小大图 ──
    working_img, scale = auto_downscale(image, max_dim=max_dim)
    if scale < 1.0:
        print(f"  [Speed] 图像已从 {image.shape[1]}x{image.shape[0]} "
              f"缩小到 {working_img.shape[1]}x{working_img.shape[0]} "
              f"(缩放比 {scale:.2f})")

    # ── 预处理 ──
    h, w = working_img.shape[:2]
    if preprocess_method == "canny":
        binary = preprocess(working_img, blur_size=blur_size,
                            canny_low=canny_low, canny_high=canny_high,
                            invert=invert_binary)
    elif preprocess_method == "threshold":
        gray = to_grayscale(working_img)
        blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        binary = to_binary(blurred, method='otsu')
        if invert_binary:
            binary = cv2.bitwise_not(binary)
    elif preprocess_method == "adaptive":
        gray = to_grayscale(working_img)
        blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        binary = to_binary(blurred, method='adaptive')
        if invert_binary:
            binary = cv2.bitwise_not(binary)
    else:
        raise ValueError(f"Unknown preprocess method: {preprocess_method}")

    return _run_pipeline(binary, working_img, image,
                         min_line_length, straight_threshold,
                         correct_method, draw_original, draw_corrected,
                         line_color, background_color, t_start,
                         fast_mode, scale, four_lines)


def process_laser_image(
    image: np.ndarray,
    laser_adaptive: bool = False,
    h_low: int = 35,
    h_high: int = 90,
    s_low: int = 40,
    v_low: int = 80,
    min_line_length: int = 30,
    straight_threshold: float = 3.0,
    correct_method: str = "adaptive",
    draw_original: bool = True,
    draw_corrected: bool = True,
    line_color: Tuple[int, int, int] = (0, 0, 255),
    background_color: Tuple[int, int, int] = (255, 255, 255),
    fast_mode: bool = True,
    max_dim: int = 1200,
    four_lines: bool = False,
) -> dict:
    """
    绿色激光线专用处理管线（自动缩小 + 快速检测）。
    Green laser line pipeline with auto-downscaling and fast detection.

    参数:
        image:              BGR 输入图像
        laser_adaptive:     自适应阈值
        h_low/h_high:       HSV 绿色色调范围
        s_low:              饱和度下限
        v_low:              明度下限
        min_line_length:    最小线条长度
        straight_threshold: 直线判定阈值
        correct_method:     矫正方法
        draw_original:      保留原始线条
        draw_corrected:     绘制矫正后线条
        line_color:         矫正线颜色（默认红色）
        background_color:   背景色
        fast_mode:          快速检测模式
        max_dim:            最大边长
        four_lines:         四线模式

    返回:
        result dict
    """
    t_start = time.time()

    # ── 缩小大图 ──
    working_img, scale = auto_downscale(image, max_dim=max_dim)
    if scale < 1.0:
        print(f"  [Speed] 图像已从 {image.shape[1]}x{image.shape[0]} "
              f"缩小到 {working_img.shape[1]}x{working_img.shape[0]} "
              f"(缩放比 {scale:.2f})")

    # ── 绿色激光提取 ──
    if laser_adaptive:
        print("  [Laser] 自适应阈值绿色激光检测")
        binary = detect_green_laser_adaptive(working_img)
    else:
        binary = detect_green_laser(
            working_img, h_low=h_low, h_high=h_high,
            s_low=s_low, v_low=v_low,
        )

    green_pct = (binary > 0).mean() * 100
    print(f"  [Laser] 绿色像素占比: {green_pct:.2f}%")

    # 如果激光提取结果太少，使用更宽松的参数
    if green_pct < 0.05:
        print("  [Laser] 绿色像素较少，尝试宽松参数...")
        binary = detect_green_laser(
            working_img, h_low=30, h_high=95,
            s_low=max(20, s_low // 2),
            v_low=max(40, v_low // 2),
            min_line_area=20,
        )
        green_pct = (binary > 0).mean() * 100
        print(f"  [Laser] 宽松检测后: {green_pct:.2f}%")

    return _run_pipeline(binary, working_img, image,
                         min_line_length, straight_threshold,
                         correct_method, draw_original, draw_corrected,
                         line_color, background_color, t_start,
                         fast_mode, scale, four_lines)


# ============================================================
#  内部公共管线 / Internal Shared Pipeline
# ============================================================

def _run_pipeline(
    binary: np.ndarray,
    working_img: np.ndarray,
    original_img: np.ndarray,
    min_line_length: int,
    straight_threshold: float,
    correct_method: str,
    draw_original: bool,
    draw_corrected: bool,
    line_color: Tuple[int, int, int],
    background_color: Tuple[int, int, int],
    t_start: float,
    fast_mode: bool,
    scale: float,
    four_lines: bool,
) -> dict:
    """
    内部共享管线：检测 → 分析 → 方向分类 → 矫正 → 统计。
    """
    h, w = binary.shape[:2]
    auto_thickness = max(1, int(min(w, h) / 200) + 1)

    # ── 线条检测与弯曲分析 ──
    all_results = detect_and_analyze(
        binary,
        min_length=min_line_length,
        straight_threshold=straight_threshold,
        fast=fast_mode,  # 快速模式跳过骨架化
    )

    if not all_results:
        print("  [Warn] 未检测到线条 / No lines detected")

    # ── 四线模式：挑选 2 横 2 竖 ──
    if four_lines and all_results:
        line_results = select_lines_by_direction(
            all_results, n_horizontal=2, n_vertical=2
        )
        print(f"  [四线] 从 {len(all_results)} 条中选出 "
              f"{sum(1 for r in line_results if r.get('orientation')=='horizontal')}横 "
              f"{sum(1 for r in line_results if r.get('orientation')=='vertical')}竖 "
              f"共 {len(line_results)} 条")
    else:
        line_results = all_results

    # ── 矫正（在缩小图上进行） ──
    if len(working_img.shape) == 2:
        working_bgr = cv2.cvtColor(working_img, cv2.COLOR_GRAY2BGR)
    else:
        working_bgr = working_img.copy()

    corrected_img = correct_image(
        working_bgr, binary, line_results,
        correct_method=correct_method,
        draw_original=draw_original,
        draw_corrected=draw_corrected,
        line_color=line_color,
        line_thickness=auto_thickness,
        background_color=background_color,
    )

    # 仅矫正线条（不加原线）
    corrected_only = correct_image_advanced(
        working_bgr, binary, line_results,
        correct_method=correct_method,
        line_color=line_color,
        line_thickness=auto_thickness,
    )

    # ── 结果映射回原始坐标 ──
    if scale < 1.0:
        full_h, full_w = original_img.shape[:2]
        corrected_full = cv2.resize(corrected_img, (full_w, full_h),
                                    interpolation=cv2.INTER_LINEAR)
        corrected_only_full = cv2.resize(corrected_only, (full_w, full_h),
                                         interpolation=cv2.INTER_LINEAR)
    else:
        corrected_full = corrected_img
        corrected_only_full = corrected_only

    # ── 统计 ──
    summary = summarize_correction(line_results)
    t_elapsed = time.time() - t_start

    return {
        'image_original': original_img,
        'image_binary': binary,
        'image_corrected': corrected_full,
        'corrected_only': corrected_only_full,
        'line_results': line_results,
        'all_lines': all_results,
        'summary': summary,
        'processing_time': t_elapsed,
        'scale': scale,
    }


# ============================================================
#  2. 输出 / Output & Visualization
# ============================================================

def show_results(result: dict, title: str = "Result") -> None:
    """显示对比图 / Show comparison."""
    grid = make_comparison_grid(
        result['image_original'],
        result['image_corrected'],
        result['corrected_only'],
    )
    h, w = grid.shape[:2]
    if w > 1800:
        scale = 1800 / w
        grid = cv2.resize(grid, (int(w * scale), int(h * scale)))

    cv2.imshow(title, grid)
    print(f"[Info] 窗口 '{title}' 已打开，按任意键关闭。")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_results(result: dict, output_dir: str, base_name: str) -> None:
    """保存输出文件 / Save results."""
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, f"{base_name}_binary.png"),
                result['image_binary'])
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_corrected.png"),
                result['image_corrected'])
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_corrected_only.png"),
                result['corrected_only'])

    grid = make_comparison_grid(
        result['image_original'],
        result['image_corrected'],
        result['corrected_only'],
    )
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_comparison.png"), grid)

    s = result['summary']
    report = f"""========================================
激光线条矫正报告 / Laser Line Correction Report
========================================
文件: {base_name}
处理耗时: {result['processing_time']:.3f} 秒

线条统计:
  - 总线条数:       {s['total_lines']}
  - 直线:           {s['straight']} (保持不变)
  - 波浪线:         {s['wavy']} (已矫正)
  - 弯曲线:         {s['curved']} (已矫正)
  - 已矫正总数:     {s['corrected_count']}

偏离度:
  - 平均偏离:       {s['avg_deviation']:.2f} px
  - 最大偏离:       {s['max_deviation']:.2f} px

方向分布:
"""
    # 添加方向信息
    lines = result.get('line_results', [])
    for r in lines:
        orientation = r.get('orientation', '?')
        a = r['analysis']
        report += f"  - 线条 #{r['line_id']}: {orientation}, {a['type']}, "
        report += f"偏离={a['max_deviation']:.1f}px, 评分={r.get('score', 0):.0f}\n"

    report += "=" * 40 + "\n"

    with open(os.path.join(output_dir, f"{base_name}_summary.txt"),
              'w', encoding='utf-8') as f:
        f.write(report)

    print(report)
    print(f"[OK] 结果已保存到: {output_dir}/")


# ============================================================
#  3. 命令行模式 / CLI Modes
# ============================================================

def handle_single_image(args: argparse.Namespace) -> None:
    """处理单张图像 / Process a single image."""
    print(f"[Info] 处理图像: {args.image}")
    image = load_image(args.image)

    # 公共参数
    common_kw = dict(
        min_line_length=args.min_length,
        straight_threshold=args.threshold,
        correct_method=args.method,
        draw_original=not args.no_original,
        fast_mode=not args.slow,
        max_dim=args.max_dim,
        four_lines=args.four_lines,
    )

    if args.laser or args.laser_adaptive:
        result = process_laser_image(
            image,
            laser_adaptive=args.laser_adaptive,
            h_low=args.laser_h_low, h_high=args.laser_h_high,
            s_low=args.laser_s_low, v_low=args.laser_v_low,
            line_color=(0, 0, 255),
            **common_kw,
        )
    else:
        result = process_image(
            image,
            preprocess_method=args.preprocess,
            blur_size=args.blur,
            canny_low=args.canny_low,
            canny_high=args.canny_high,
            line_color=(0, 0, 0),
            invert_binary=args.no_invert,
            **common_kw,
        )

    base_name = os.path.splitext(os.path.basename(args.image))[0]
    output_dir = args.output or os.path.join(
        os.path.dirname(args.image) or '.', 'output'
    )
    save_results(result, output_dir, base_name)

    if args.viz:
        show_results(result, f"Line Correction - {base_name}")


def handle_batch(args: argparse.Namespace) -> None:
    """批量处理 / Batch process."""
    input_dir = args.batch
    if not os.path.isdir(input_dir):
        print(f"[Error] 目录不存在: {input_dir}")
        sys.exit(1)

    exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp')
    files = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(exts)])
    if not files:
        print(f"[Error] 目录中没有图像文件: {input_dir}")
        sys.exit(1)

    output_dir = args.output or os.path.join(input_dir, 'output')
    print(f"[Info] 批量处理 {len(files)} 张图像，输出目录: {output_dir}")

    common_kw = dict(
        min_line_length=args.min_length,
        straight_threshold=args.threshold,
        correct_method=args.method,
        draw_original=not args.no_original,
        fast_mode=not args.slow,
        max_dim=args.max_dim,
        four_lines=args.four_lines,
    )

    total_time = 0.0
    total_corrected = 0

    for idx, fname in enumerate(files):
        fpath = os.path.join(input_dir, fname)
        print(f"  [{idx+1}/{len(files)}] {fname} ... ", end="", flush=True)

        try:
            image = load_image(fpath)

            if args.laser or args.laser_adaptive:
                result = process_laser_image(
                    image, laser_adaptive=args.laser_adaptive, **common_kw)
            else:
                result = process_image(
                    image, preprocess_method=args.preprocess,
                    blur_size=args.blur, canny_low=args.canny_low,
                    canny_high=args.canny_high,
                    invert_binary=args.no_invert, **common_kw)

            base_name = os.path.splitext(fname)[0]
            save_results(result, output_dir, base_name)

            s = result['summary']
            total_time += result['processing_time']
            total_corrected += s['corrected_count']
            print(f"OK ({result['processing_time']:.2f}s, {s['corrected_count']} corrected)")

        except Exception as e:
            print(f"ERROR: {e}")

    print(f"\n批量完成: {len(files)} 张, 总耗时 {total_time:.1f}s, "
          f"总矫正 {total_corrected} 条")


def handle_webcam(args: argparse.Namespace) -> None:
    """实时摄像头 / Real-time webcam."""
    print("[Info] 启动摄像头 (q:退出, s:保存)")
    if args.laser:
        print("[Info] 绿色激光检测模式 ACTIVE")

    cap = cv2.VideoCapture(getattr(args, 'webcam', 0) or 0)
    if not cap.isOpened():
        print("[Error] 无法打开摄像头")
        sys.exit(1)

    frame_count = 0
    common_kw = dict(
        min_line_length=args.min_length,
        straight_threshold=args.threshold,
        correct_method=args.method,
        draw_original=not args.no_original,
        fast_mode=not args.slow,
        max_dim=args.max_dim,
        four_lines=args.four_lines,
    )

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        if frame_count % 3 != 0:
            continue

        try:
            if args.laser or args.laser_adaptive:
                result = process_laser_image(
                    frame, laser_adaptive=args.laser_adaptive, **common_kw)
            else:
                result = process_image(
                    frame, preprocess_method=args.preprocess,
                    blur_size=args.blur, canny_low=args.canny_low,
                    canny_high=args.canny_high,
                    invert_binary=args.no_invert, **common_kw)

            display = result['image_corrected']
            s = result['summary']
            info = (f"Lines:{s['total_lines']} Corr:{s['corrected_count']} "
                    f"{result['processing_time']:.1f}s")
            cv2.putText(display, info, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Laser Line Correction (q:quit, s:save)", display)

        except Exception as e:
            cv2.imshow("Laser Line Correction", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite(f"capture_{int(time.time())}.png", display)
            print("[OK] 已保存")

    cap.release()
    cv2.destroyAllWindows()


# ============================================================
#  4. 命令行参数 / CLI
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="绿色激光波浪线识别与矫正 / Green Laser Line Detection & Correction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 识别并矫正4条激光线（2横2竖）
  python main.py -i D:/truckpicture/xxx.jpg --laser --four-lines --viz

  # 快速处理（自动缩小，适合大图）
  python main.py -i D:/truckpicture/xxx.jpg --laser --four-lines --max-dim 1000

  # 自适应激光检测
  python main.py -i D:/truckpicture/xxx.jpg --laser-adaptive --four-lines

  # 批量处理整个目录
  python main.py --batch D:/truckpicture/ --laser --four-lines

  # 调试模式（精确检测，慢但精细）
  python main.py -i test.jpg --laser --slow --viz
        """
    )

    # ── 输入来源 ──
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--image", "-i", type=str,
                             help="单张图像路径")
    input_group.add_argument("--batch", "-b", type=str,
                             help="批量处理目录")
    input_group.add_argument("--webcam", "-w", nargs="?", const=0, type=int,
                             help="摄像头设备ID (默认 0)")

    # ── 模式选择 ──
    parser.add_argument("--laser", action="store_true",
                        help="绿色激光检测模式 (默认: G-max(R,B)差值法)")
    parser.add_argument("--laser-adaptive", action="store_true",
                        help="自适应绿色激光阈值")
    parser.add_argument("--four-lines", action="store_true",
                        help="四线模式: 自动识别2横+2竖共4条激光线")

    # ── 预处理 ──
    parser.add_argument("--preprocess", "-p", type=str, default="canny",
                        choices=["canny", "threshold", "adaptive"],
                        help="预处理方式 (default: canny)")
    parser.add_argument("--blur", type=int, default=5,
                        help="高斯模糊核 (default: 5)")
    parser.add_argument("--canny-low", type=int, default=50)
    parser.add_argument("--canny-high", type=int, default=150)

    # ── 激光HSV参数 ──
    laser_group = parser.add_argument_group("绿色激光HSV参数")
    laser_group.add_argument("--laser-h-low", type=int, default=35,
                             help="HSV H下限 (default: 35)")
    laser_group.add_argument("--laser-h-high", type=int, default=90,
                             help="HSV H上限 (default: 90)")
    laser_group.add_argument("--laser-s-low", type=int, default=40,
                             help="HSV S下限 (default: 40)")
    laser_group.add_argument("--laser-v-low", type=int, default=80,
                             help="HSV V下限 (default: 80)")

    # ── 检测参数 ──
    parser.add_argument("--min-length", "-ml", type=int, default=30,
                        help="最小线条长度 (default: 30)")
    parser.add_argument("--threshold", "-t", type=float, default=3.0,
                        help="直线判定阈值 (default: 3.0)")

    # ── 矫正参数 ──
    parser.add_argument("--method", "-m", type=str, default="adaptive",
                        choices=["adaptive", "projection", "ransac"],
                        help="矫正方法 (default: adaptive)")

    # ── 速度控制 ──
    parser.add_argument("--max-dim", type=int, default=1200,
                        help="最大边长，超过自动缩小 (default: 1200, 0=不缩小)")
    parser.add_argument("--slow", action="store_true",
                        help="精确模式（使用骨架化，慢但精度高）")

    # ── 输出 ──
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出目录")
    parser.add_argument("--viz", "-v", action="store_true",
                        help="显示可视化窗口")
    parser.add_argument("--no-original", action="store_true",
                        help="不保留原始线条")
    parser.add_argument("--no-invert", action="store_true",
                        help="不反转二值图")

    return parser


# ============================================================
#  5. 主入口 / Main Entry Point
# ============================================================

def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    print(f"[Info] OpenCV {cv2.__version__} | NumPy {np.__version__}")

    if args.laser or args.laser_adaptive:
        print("[Info] 模式: 绿色激光检测")
    else:
        print("[Info] 模式: 通用线条检测")

    if args.four_lines:
        print("[Info] 四线模式: 2横+2竖")
    if not args.slow:
        print("[Info] 快速模式 | 最大边长: {}px".format(
            args.max_dim if args.max_dim > 0 else "不限"))

    print()

    if args.image:
        if not os.path.isfile(args.image):
            print(f"[Error] 文件不存在: {args.image}")
            sys.exit(1)
        handle_single_image(args)
    elif args.batch:
        handle_batch(args)
    elif args.webcam is not None:
        handle_webcam(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
