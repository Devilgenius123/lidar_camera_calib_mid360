# camera_calib — 相机-LiDAR 标定

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

一种基于几何模板匹配的 LiDAR-相机自动外参标定方法。使用**普通棋盘格**即可完成标定，不需要定制靶标或自然墙角。

## 依赖

- Python 3.8+, NumPy, OpenCV, SciPy
- [Open3D](https://www.open3d.org/) (点云处理)
- [PyYAML](https://pyyaml.org/)
- 海康 MVS SDK (`/opt/MVS/lib`), Python 绑定在 `/opt/MVS/Samples/aarch64/Python/MvImport/`
- 海康相机封装类 `hik_camera.py`（需自行提供或置于 `PYTHONPATH`）
- Livox ROS2 Driver (`livox_ros_driver2`), 发布 `/livox/lidar` 话题

## 硬件

| 设备 | 型号 | 备注 |
|------|------|------|
| 相机 | 海康 MV-CS060-10UC | 3.5mm F2.4 镜头, 3072×2048 |
| 雷达 | Livox Mid-360 | 360°×59° FOV, 非重复扫描 |
| 棋盘格 | 10×8 内角点, 方格 20mm, 外框 22×18cm | 贴硬板, 立放使用 |

## 目录结构

```
camera_calib/
├── scripts/
│   ├── calibrate_intrinsics.py     ← ① 内参标定
│   ├── capture_lidar_camera.py     ← ② 采集训练数据 → calib_data/
│   ├── capture_test_data.py        ← ②b 采集实验组 → calib_test/
│   ├── calibrate_extrinsics.py     ← ③ 外参标定
│   ├── verify_calibration.py       ← ④ 可视化验证
│   └── validate_calibration.py     ← ④b 定量验证
│
├── config/                         ← 标定参数
│   ├── camera_intrinsics.yaml
│   ├── extrinsics.yaml
│   └── calibration.yaml
│
├── calib_imgs/                     ← 内参照片 (MVS 拍摄, .bmp)
├── calib_data/                     ← 训练组数据 (.png + .pcd)
└── calib_test/                     ← 实验组数据 (.png + .pcd)
```

## 操作步骤

### Step 1: 相机内参标定

MVS 客户端拍摄棋盘格照片，存到 `calib_imgs/`。拍 20+ 张：正中/四角/近(0.5m)/远(2m)/倾斜。

```bash
python3 scripts/calibrate_intrinsics.py
```

输出: `config/camera_intrinsics.yaml`

### Step 2: 采集外参训练数据

棋盘格立放，正对相机+雷达。6-8 组不同位置：

```bash
MVCAM_COMMON_RUNENV=/opt/MVS/lib python3 scripts/capture_lidar_camera.py
```

| # | 距离 | 方位 |
|---|------|------|
| 1 | ~1m | 正中 |
| 2 | ~1m | 偏右 |
| 3 | ~1m | 偏左 |
| 4 | ~1.5m | 正中 |
| 5 | ~1.5m | 偏右 |
| 6 | ~0.5m | 正中 |
| 7 | ~0.7m | 偏左 |
| 8 | ~1.2m | 正中 |

按 **Enter** 采集, **q** 退出。数据存到 `calib_data/`。

### Step 3: 外参标定

```bash
python3 scripts/calibrate_extrinsics.py --dir calib_data/
```

自动完成: LiDAR ROI + DBSCAN(自适应eps) + RANSAC → 相机 IPPE+ITERATIVE → 四元数LM联合优化 → 输出。

要求 ≥4 组有效。

### Step 4: 验证

**可视化**:

```bash
python3 scripts/verify_calibration.py
```

绿框=相机角点, 蓝圈=LiDAR 板子中心投影。蓝圈在绿框内 = 标定正确。输出 `verify_overlay.jpg`。

**定量验证** (采集实验组):

```bash
# 采集实验组 (3-5 组，不要用训练组里的位置)
MVCAM_COMMON_RUNENV=/opt/MVS/lib python3 scripts/capture_test_data.py

# 跑验证
python3 scripts/validate_calibration.py \
    --train-dir calib_data/ \
    --test-dir  calib_test/
```

输出每组的像素误差和 3D 物理误差。3D 误差是真实精度指标，像素误差受距离影响不做直接对比。

## 精度指标

| 指标 | 数值 |
|------|------|
| 内参重投影误差 | 1.04 px |
| 法向量对齐误差 | 0.94° |
| 中心对齐误差 | 0.9 cm |
| 实验组 3D 坐标融合误差 | **2.0 cm** |

> **注意**: 像素误差随距离变化（0.7m 处 1cm=22px，1.5m 处 1cm=10px），3D 物理误差才是标定精度的真实指标。

## 标定效果

![标定验证](verify_overlay.jpg)

> 绿框 = 相机检测到的棋盘格角点 | 蓝圈 = LiDAR 棋盘格中心投影到图像
> 蓝圈在绿框内 = 标定正确。验证数据来自训练组外的独立实验组。

## 标定方法

**法向量对齐 + scipy LM 联合优化**: 相机 solvePnP 和 LiDAR RANSAC 各自独立检测棋盘格平面，scipy least_squares 同时优化旋转（四元数流形）和平移，Huber Loss 自动降权离群值，内点数加权提升好数据贡献。

| 优势 | 说明 |
|------|------|
| 双传感器独立 | 不需要 2D-3D 点匹配 |
| Ceres 等效 | scipy LM + 四元数 + Huber Loss |
| 自适应鲁棒 | eps 自适应距离 / 内点加权 / 自动剔除 |
| 可量化验证 | 训练/实验分组，3D 误差直接衡量融合精度 |

## 输出文件

```yaml
# config/camera_intrinsics.yaml
fx, fy, cx, cy       # 内参数
k1, k2, p1, p2, k3   # 畸变系数
camera_matrix        # 3×3 矩阵

# config/extrinsics.yaml
R: [[...],[...],[...]]   # 3×3 旋转矩阵 (LiDAR→相机)
t: [[...],[...],[...]]   # 3×1 平移向量 (m)

# config/calibration.yaml
yaw_offset, pitch_offset   # 角度偏移 (°)
```
