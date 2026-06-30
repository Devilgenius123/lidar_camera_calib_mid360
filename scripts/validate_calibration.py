#!/usr/bin/env python3
"""
外参定量验证: 训练组标定 → 实验组测试

用法:
  # 1. 先采集实验组: MVCAM_COMMON_RUNENV=/opt/MVS/lib python3 capture_lidar_camera.py
  #    把实验组数据放到 calib_test/ 目录

  # 2. 运行验证:
  python3 ~/pole_ws/camera_calib/scripts/validate_calibration.py \
      --train-dir ~/pole_ws/camera_calib/calib_data/ \
      --test-dir  ~/pole_ws/camera_calib/calib_test/
"""
import sys, os, argparse, glob, math, numpy as np, cv2, yaml
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(SCRIPT_DIR, 'config')

PATTERN = (10, 8); SQUARE = 0.020
ROI_AZ = (-25, 20); ROI_EL = (-15, 25); ROI_DIST = (0.2, 3.5)
SIZE_W = (0.10, 0.45); SIZE_H = (0.08, 0.40); DIST_TOL = 0.8


def load_intrinsics():
    with open(os.path.join(CONFIG_DIR, 'camera_intrinsics.yaml')) as f:
        d = yaml.safe_load(f)
    K = np.array(d['camera_matrix'], dtype=np.float64)
    D = np.array(d['distortion'], dtype=np.float64).reshape(1, -1)
    return K, D


def build_objp():
    objp = np.zeros((80, 3), np.float32)
    objp[:, :2] = np.mgrid[0:10, 0:8].T.reshape(-1, 2) * SQUARE
    objp[:, 0] -= objp[:, 0].mean()
    objp[:, 1] -= objp[:, 1].mean()
    return objp


def detect_lidar_plane(pts, cam_dist):
    r = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2 + pts[:, 2]**2)
    azi = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    ele = np.degrees(np.arctan2(pts[:, 2],
                      np.sqrt(pts[:, 0]**2 + pts[:, 1]**2 + 1e-10)))
    pts_roi = pts[(azi >= ROI_AZ[0]) & (azi <= ROI_AZ[1]) &
                  (ele >= ROI_EL[0]) & (ele <= ROI_EL[1]) &
                  (r >= ROI_DIST[0]) & (r <= ROI_DIST[1])]
    if len(pts_roi) < 20:
        return None

    cp = o3d.geometry.PointCloud()
    cp.points = o3d.utility.Vector3dVector(pts_roi)
    est_range = float(np.median(np.linalg.norm(pts_roi, axis=1)))
    adaptive_eps = max(0.004 * est_range + 0.004, 0.012)
    labels = np.asarray(cp.cluster_dbscan(eps=adaptive_eps, min_points=8,
                                            print_progress=False))

    best = None
    for cid in range(labels.max() + 1):
        cl = pts_roi[labels == cid]
        if len(cl) < 12:
            continue
        try:
            clp = o3d.geometry.PointCloud()
            clp.points = o3d.utility.Vector3dVector(cl)
            pm, inl = clp.segment_plane(0.006, 3, 200)
            ipts = cl[np.asarray(inl)]
            if len(ipts) < 8:
                continue
            a, b, c, d = pm
            nn = np.array([a, b, c]); nn /= np.linalg.norm(nn)
            ct = ipts.mean(axis=0); ld = np.linalg.norm(ct)
            if abs(ld - cam_dist) > DIST_TOL:
                continue
            u_idx = int(np.argmin(np.abs(nn)))
            u = np.zeros(3); u[u_idx] = 1.0
            u -= np.dot(u, nn) * nn; u /= np.linalg.norm(u)
            v = np.cross(nn, u)
            bw = ((ipts - ct) @ u).ptp(); bh = ((ipts - ct) @ v).ptp()
            if SIZE_W[0] < bw < SIZE_W[1] and SIZE_H[0] < bh < SIZE_H[1]:
                score = abs(bw - 0.22) + abs(bh - 0.18)
                if best is None or score < best[0]:
                    best = (score, ct, nn, len(ipts))
        except RuntimeError:
            pass
    return None if best is None else best[1:]


def collect_groups(data_dir, K, objp):
    """从目录收集有效组"""
    groups = []
    for img_f in sorted(glob.glob(os.path.join(data_dir, '*.png'))):
        pcd_f = img_f.replace('.png', '.pcd')
        if not os.path.exists(pcd_f):
            continue
        name = os.path.basename(img_f)[:15]
        img = cv2.imread(img_f)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN)
        if not found:
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        ret, rv, tv = cv2.solvePnP(objp, corners, K, None,
                                     flags=cv2.SOLVEPNP_ITERATIVE)
        if not ret:
            continue
        R_cam, _ = cv2.Rodrigues(rv)
        ct_cam = tv.ravel()
        n_cam = R_cam[:, 2]
        if n_cam @ ct_cam < 0:
            n_cam = -n_cam
        cam_dist = np.linalg.norm(ct_cam)

        pcd = o3d.io.read_point_cloud(pcd_f)
        pts = np.asarray(pcd.points).astype(np.float64)
        result = detect_lidar_plane(pts, cam_dist)
        if result is None:
            continue
        ct_lidar, n_lidar, n_inliers = result
        if n_lidar @ ct_lidar < 0:
            n_lidar = -n_lidar

        groups.append({
            'name': name, 'ct_cam': ct_cam, 'n_cam': n_cam,
            'ct_lidar': ct_lidar, 'n_lidar': n_lidar,
            'n_inliers': n_inliers, 'cam_dist': cam_dist,
        })
    return groups


def calibrate_lm(groups):
    """scipy LM 联合优化"""
    Lc = np.array([g['ct_lidar'] for g in groups])
    Cc = np.array([g['ct_cam'] for g in groups])
    Ln = np.array([g['n_lidar'] for g in groups])
    Cn = np.array([g['n_cam'] for g in groups])
    n = len(groups)

    inlier_weights = np.array([g['n_inliers'] for g in groups], dtype=float)
    inlier_weights /= inlier_weights.mean()

    H = Ln.T @ Cn; U, _, Vt = np.linalg.svd(H)
    R_svd = Vt.T @ U.T
    if np.linalg.det(R_svd) < 0:
        Vt[-1] *= -1; R_svd = Vt.T @ U.T
    t_svd = np.median(Cc - (R_svd @ Lc.T).T, axis=0)
    q_svd = Rotation.from_matrix(R_svd).as_quat()
    x0 = np.array([q_svd[3], q_svd[0], q_svd[1], q_svd[2], *t_svd])

    def residual(params):
        q = params[:4]; q /= np.linalg.norm(q)
        t_ = params[4:7]
        qx, qy, qz, qw = q[1], q[2], q[3], q[0]
        R_ = np.array([[1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
                       [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
                       [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]])
        res = []
        for i in range(n):
            res.extend((R_ @ Lc[i] + t_ - Cc[i]) * inlier_weights[i])
            res.extend((R_ @ Ln[i] - Cn[i]) * 0.5)
        return np.array(res)

    result = least_squares(residual, x0, method='trf', loss='huber',
                           max_nfev=200, ftol=1e-8, xtol=1e-8)
    q = result.x[:4]; q /= np.linalg.norm(q)
    qx, qy, qz, qw = q[1], q[2], q[3], q[0]
    R = np.array([[1-2*qy**2-2*qz**2, 2*qx*qy-2*qz*qw, 2*qx*qz+2*qy*qw],
                  [2*qx*qy+2*qz*qw, 1-2*qx**2-2*qz**2, 2*qy*qz-2*qx*qw],
                  [2*qx*qz-2*qy*qw, 2*qy*qz+2*qx*qw, 1-2*qx**2-2*qy**2]])
    t = result.x[4:7]
    return R, t


def main():
    parser = argparse.ArgumentParser(description="外参定量验证")
    parser.add_argument('--train-dir', required=True, help="训练数据目录")
    parser.add_argument('--test-dir', required=True, help="实验组数据目录")
    args = parser.parse_args()

    K, D = load_intrinsics()
    objp = build_objp()

    # 训练组
    train_groups = collect_groups(args.train_dir, K, objp)
    n_train = len(train_groups)
    print(f"训练组: {n_train} 组有效")
    if n_train < 4:
        print("❌ 训练组不足4组")
        sys.exit(1)

    # 标定
    R, t = calibrate_lm(train_groups)
    rv, _ = cv2.Rodrigues(R)
    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    pitch = math.degrees(math.asin(-R[2, 0]))
    print(f"标定: 右{-t[1]*100:.1f}cm 上{-t[0]*100:.1f}cm 后{-t[2]*100:.1f}cm\n")

    # 实验组
    test_groups = collect_groups(args.test_dir, K, objp)
    n_test = len(test_groups)
    if n_test == 0:
        print("⚠️ 实验组: 0 组有效 (棋盘格/雷达未检测到)")
        print("   请确保实验组数据已采集并存到 --test-dir")
        sys.exit(1)

    print(f"实验组: {n_test} 组\n")
    print(f"{'测试组':>16} {'Cam距离':>8} {'LiDAR距离':>8} "
          f"{'像素误差':>10} {'3D误差':>8}")
    print(f"{'-'*58}")

    errors_px, errors_cm = [], []
    for g in test_groups:
        pred_3d = R @ g['ct_lidar'] + t
        pred_2d, _ = cv2.projectPoints(
            pred_3d.reshape(1, 3).astype(np.float32), np.zeros(3), np.zeros(3), K, D)
        pred_2d = pred_2d.reshape(-1)

        true_3d_2d, _ = cv2.projectPoints(
            g['ct_cam'].reshape(1, 3).astype(np.float32), np.zeros(3), np.zeros(3), K, D)
        true_2d = true_3d_2d.reshape(-1)

        err_px = np.linalg.norm(pred_2d - true_2d)
        err_cm = np.linalg.norm(pred_3d - g['ct_cam']) * 100
        errors_px.append(err_px); errors_cm.append(err_cm)

        print(f"  {g['name']:>16}  {g['cam_dist']:>8.2f}  "
              f"{np.linalg.norm(g['ct_lidar']):>8.2f}  {err_px:>10.1f}  {err_cm:>8.1f}")

    print(f"{'-'*58}")
    print(f"  {'统计':>16}  {'':>8}  {'':>8}  "
          f"{np.mean(errors_px):>10.1f}  {np.mean(errors_cm):>8.1f}")
    print(f"  {'std':>16}  {'':>8}  {'':>8}  "
          f"{np.std(errors_px):>10.1f}  {np.std(errors_cm):>8.1f}")

    mean_px = np.mean(errors_px)
    grade = "A" if mean_px < 5 else "B" if mean_px < 10 else "C" if mean_px < 20 else "D"
    print(f"\n✅ 实验组像素误差均值={mean_px:.1f}px  等级={grade}")
    print(f"   A<5px  B<10px  C<20px  D≥20px")


if __name__ == '__main__':
    main()
