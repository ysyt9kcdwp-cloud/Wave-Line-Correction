# Wave/Curved Line Detection & Correction 波浪弯曲线条识别与矫正

> **Detect wavy/curved lines (including green laser lines) and correct them into perfect straight lines — preserving original start and end positions.**
>
> **检测波浪形、卷曲或扭曲的线条（包括绿色激光线），自动矫正为标准直线，同时保留线条原始的起止位置。**

---

## 📖 Project Introduction 项目介绍

This project provides a complete **Python + OpenCV** pipeline for detecting and correcting wavy/curved lines. It supports **two major detection modes**:

| Mode 模式 | Description 描述 | Use Case 适用场景 |
|-----------|------------------|-----------------|
| **General Line 通用线条** | Edge detection + contour analysis 边缘检测+轮廓分析 | Scanned docs, drawings, sketches 扫描件、图纸、草图 |
| **Green Laser 绿色激光** | HSV color-based green extraction HSV色彩绿色提取 | Green laser line straightening 绿色激光线矫直 |

### Key Features 核心特性

- ✅ **Preserves endpoints 保留端点** — only modifies intermediate wavy/curved portions
- ✅ **Intelligent classification 智能分类** — straight / wavy / curved auto-detection
- ✅ **Green laser optimized 绿色激光优化** — HSV-based color detection with adaptive thresholding
- ✅ **Multiple correction strategies 多种矫正策略** — adaptive, projection, RANSAC
- ✅ **Batch processing 批量处理** — process entire folders
- ✅ **Real-time webcam 实时摄像头** — live green laser detection

---

## 🔬 Technical Principle 技术原理

### Pipeline Overview 管线总览

```
                          ┌─ General Line ──→ Edge Detection → Binary
Input Image ─→ Mode Select ┤
                          └─ Green Laser ──→ HSV Color Filter → Mask
                                                    │
                                                    ↓
                              Line Detection ←─ Skeletonization ←─ Binary/Mask
                                    │
                                    ↓
                           Curvature Analysis
                           ┌─ Straight ──→ No correction needed
                           ├─ Wavy ──────→ Projection + Smoothing
                           └─ Curved ────→ Piecewise linearization
                                    │
                                    ↓
                            Corrected Output
```

### 1. Preprocessing 预处理

**General Mode 通用模式** — `preprocess()`:
- Grayscale → GaussianBlur → Canny Edge → Morphology
- Output: white lines on black background

**Laser Mode 激光模式** — `detect_green_laser()`:
- BGR → HSV conversion
- HSV range filtering (default H: 45-85, S: 80-255, V: 150-255)
- Morphological open/close to clean noise
- Small-area contour filtering (>100px²)

### 2. Line Detection 线条检测

- **Zhang-Suen skeletonization** 细化至 1 像素宽骨架
- **Connected component labeling** 连通域标记
- **Filtering** 过滤: aspect ratio > 3, length > threshold, width < threshold

### 3. Curvature Analysis 弯曲度分析

Multi-metric classification for each detected line:

| Metric 指标 | Formula 公式 | What it detects 检测目标 |
|-------------|-------------|-------------------------|
| **Max deviation 最大偏离** | max(\|d_i\|), d_i = signed distance to endpoint line | Overall curvature 整体弯曲度 |
| **Zero crossings 零交叉** | count of d_i crossing zero | Waviness / number of waves 波浪/周期 |
| **Menger curvature 曲率** | κ_i = 2·area(p_{i-w}, p_i, p_{i+w}) / (a·b·c) | Local bending 局部弯曲度 |

**Classification Rules 分类规则**:
- `max_deviation < threshold` → **Straight** (skip)
- `zero_crossings ≥ 2` → **Wavy** (project + smooth)
- `otherwise` → **Curved** (piecewise correction)

### 4. Correction Strategies 矫正策略

| Method 方法 | Wavy Line 波浪线 | Curved Line 弯曲线 |
|------------|-----------------|-------------------|
| **adaptive** (default) | Project to endpoint line + curvature-weighted blend 投影+曲率加权混合 | Divide into 3 segments, project each 分三段投影 |
| **projection** | All points → endpoint line 所有点投影到端点连线 | Same 同上 |
| **ransac** | Robust RANSAC fit + project 鲁棒拟合+投影 | Same 同上 |

All methods preserve the **first and last point** of each line.

---

## 📁 Project Structure 项目结构

```
wavy-line-correction/
├── main.py              # Entry point / CLI (laser mode included)
├── line_detect.py       # Line detection & curvature analysis
├── line_correct.py      # Line fitting & correction
├── utils.py             # Preprocessing, skeletonization, green laser detection
├── README.md            # This file
└── requirements.txt     # Dependencies
```

---

## ⚙️ Environment Dependencies 环境依赖

| Package | Version | Purpose |
|---------|---------|---------|
| Python | ≥ 3.8 | Runtime |
| opencv-python | ≥ 4.5.0 | Image processing |
| numpy | ≥ 1.20.0 | Numerical computation |

### Installation 安装

```bash
pip install opencv-python numpy
```

---

## 🚀 Usage 使用方法

### General Line Detection 通用线条检测

```bash
# Single image 单张图像
python main.py --image test.jpg

# With visualization 可视化
python main.py --image test.jpg --viz

# Batch processing 批量处理
python main.py --batch ./images/
```

### Green Laser Detection 绿色激光检测 🌿

```bash
# Basic laser detection 基本激光检测
python main.py --image laser_test.jpg --laser

# Adaptive thresholding (auto-tune HSV) 自适应阈值
python main.py --image laser_test.jpg --laser-adaptive

# Tune HSV parameters 调优 HSV 参数
python main.py --image laser_test.jpg --laser \
    --laser-h-low 40 --laser-h-high 90 \
    --laser-s-low 60 --laser-v-low 100

# Show comparison 显示对比
python main.py --image laser_test.jpg --laser --viz
```

### Real-time Webcam 实时摄像头

```bash
# General line detection 通用线条
python main.py --webcam

# Green laser detection 绿色激光
python main.py --webcam --laser

# Press 'q' to quit / 's' to save
# 按 'q' 退出 / 按 's' 保存
```

### All Options 完整选项

```bash
python main.py --image <path> \
    --laser                              # Enable laser mode 激光模式
    --laser-adaptive                     # Auto HSV tuning 自动调参
    --laser-h-low 45 --laser-h-high 85   # HSV hue range 色调范围
    --laser-s-low 80                     # Saturation threshold 饱和度
    --laser-v-low 150                    # Value (brightness) threshold 明度
    --method adaptive                    # Correction method 矫正方法
    --threshold 3.0                      # Straightness threshold 直线阈值
    --min-length 50                      # Min line length (px) 最小线长
    --output ./results/                  # Output directory 输出目录
    --viz                                # Show window 显示窗口
```

### Green Laser HSV Tuning Guide 激光 HSV 调优指南

| Environment 场景 | H range 色调 | S min 饱和度 | V min 明度 |
|-----------------|-------------|-------------|-----------|
| Dark room, bright laser 暗室强激光 | 40-90 | 80 | 200 |
| Indoor lighting 室内光照 | 45-85 | 80 | 150 |
| Outdoor sunlight 室外日光 | 35-95 | 60 | 100 |
| Weak/reflected laser 弱/反射激光 | 35-95 | 40 | 80 |

---

## 🖼️ Application Scenarios 应用场景

- **🔫 Green laser alignment 绿色激光校准**: Detect and correct laser lines from laser projectors / levels 检测并矫正激光投线仪发出的绿色激光线
- **📄 Document scanning 文档扫描**: Correct wavy lines from book binding curves 矫正装订导致的波浪线
- **📐 Engineering drawings 工程图纸**: Straighten hand-drawn or blueprinted lines 矫正手绘/蓝图线条
- **🔬 Scientific imaging 科学图像**: Straighten reference lines in experimental setups 矫正实验参考线
- **🏗️ Construction lasers 建筑激光**: Correct projected laser lines for accurate measurement 矫正建筑投线激光

---

## 📊 Example Output

```
========================================
Wavy Line Correction Report / 矫正报告
========================================
文件: laser_calibration
处理耗时: 0.156 秒 / seconds

线条统计 / Line Statistics:
  - 总线条数 / Total:       3
  - 直线 / Straight:         1 (保持不变)
  - 波浪线 / Wavy:           1 (已矫正)
  - 弯曲 / Curved:           1 (已矫正)
  - 已矫正总数 / Corrected:  2

偏离度 / Deviation:
  - 平均偏离 / Avg:         4.21 px
  - 最大偏离 / Max:         15.70 px
========================================
```

---

## 📝 License

MIT License — Free for academic and commercial use.

---

*Built with Python, OpenCV, and green laser pointers. 🔦*
