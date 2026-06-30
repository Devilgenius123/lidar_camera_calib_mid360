#!/usr/bin/env python3
"""
相机内参标定 (离线) — 从 calib_imgs/ 读取 MVS 保存的照片

用法:
  1. MVS 客户端拍摄棋盘格照片, 存到 calib_imgs/
  2. python3 calibrate_intrinsics.py

棋盘格: 7×5 内角点, 方格 20mm
输出: camera_intrinsics.yaml
"""
import sys, os, glob
import numpy as np, cv2, yaml

OUTPUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(OUTPUT_DIR, "calib_imgs")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "config", "camera_intrinsics.yaml")

PATTERN = (10, 8)
SQUARE_SIZE = 0.020


def main():
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, '*.bmp'))) + \
                sorted(glob.glob(os.path.join(IMG_DIR, '*.png')))

    if not img_files:
        print(f"❌ {IMG_DIR}/ 中没有照片, 请用 MVS 拍照存入")
        sys.exit(1)

    print(f"{len(img_files)} 张照片, 检测中...")

    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    objpoints, imgpoints = [], []
    ok_count, fail_count = 0, 0

    for f in img_files:
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN, None)

        if not found:
            found, corners = cv2.findChessboardCorners(
                gray, PATTERN,
                cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)

        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            objpoints.append(objp)
            imgpoints.append(corners)
            ok_count += 1
        else:
            fail_count += 1

    print(f"  成功: {ok_count}  失败: {fail_count}")

    if ok_count < 10:
        print(f"❌ 至少需要 10 张, 当前 {ok_count}")
        sys.exit(1)

    h, w = gray.shape[:2]
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, (w, h), None, None)

    fx, fy = mtx[0, 0], mtx[1, 1]
    cx, cy = mtx[0, 2], mtx[1, 2]

    print(f"\n重投影误差: {ret:.4f} px")
    print(f"fx={fx:.2f}  fy={fy:.2f}")
    print(f"cx={cx:.2f}  cy={cy:.2f}")
    print(f"畸变: {dist.ravel()}")

    out = {
        'image_width': w, 'image_height': h,
        'camera_matrix': mtx.tolist(),
        'distortion': dist.tolist(),
        'fx': float(fx), 'fy': float(fy),
        'cx': float(cx), 'cy': float(cy),
        'reprojection_error': float(ret),
        'pattern': list(PATTERN),
        'square_size_m': SQUARE_SIZE,
        'num_images': ok_count,
    }

    with open(OUTPUT_FILE, 'w') as f:
        yaml.dump(out, f, default_flow_style=False)

    print(f"\n✅ {OUTPUT_FILE}")


if __name__ == '__main__':
    main()
