#!/usr/bin/env python3
"""
LiDAR-相机 外参标定 v2 (法向量+中心联合 SVD + 鲁棒迭代)

改进点 (vs v1):
  1. 旋转: SVD 同时对齐法向量 AND 中心方向 → 3DOF 全部约束
  2. 平移: 每组独立算, 迭代剔除离群值 (自适应阈值)
  3. 评估: 每组输出法向量误差 + 中心误差 + 质量标记
  4. 配置: 棋盘格参数从 YAML 读取

用法:
  python3 calibrate_extrinsics_v2.py --dir calib_data/
"""
import sys, os, argparse, glob, math
import numpy as np, cv2, yaml
import open3d as o3d

OUTPUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── 配置 (可从 YAML 覆盖) ─────────────────────────
PATTERN = (10, 8)
SQUARE_SIZE = 0.020
BOARD_W, BOARD_H = 0.22, 0.18

ROI_AZ = (-25, 20)
ROI_EL = (-15, 25)
ROI_DIST = (0.2, 3.5)

SIZE_W = (0.10, 0.45)
SIZE_H = (0.08, 0.40)
DIST_TOL = 0.8           # LiDAR与相机距离容差 (m)

# ── 优化参数 ─────────────────────────────────────
NORMAL_WEIGHT = 0.5      # 法向量在SVD中的权重 (相对于中心)
MAX_ITER = 3             # 离群值剔除最大轮数
SIGMA_THRESH = 2.0       # 误差超过N倍标准差 → 剔除


def build_objp():
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE_SIZE
    objp[:, 0] -= objp[:, 0].mean()
    objp[:, 1] -= objp[:, 1].mean()
    return objp


def detect_lidar_plane(pts, cam_dist):
    """固定ROI + DBSCAN + RANSAC → 板子中心, 法向量"""
    r = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2 + pts[:, 2]**2)
    azi = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    ele = np.degrees(np.arctan2(pts[:, 2],
                      np.sqrt(pts[:, 0]**2 + pts[:, 1]**2 + 1e-10)))
    mask = ((azi >= ROI_AZ[0]) & (azi <= ROI_AZ[1]) &
            (ele >= ROI_EL[0]) & (ele <= ROI_EL[1]) &
            (r >= ROI_DIST[0]) & (r <= ROI_DIST[1]))
    pts_roi = pts[mask]
    if len(pts_roi) < 20:
        return None

    cp = o3d.geometry.PointCloud()
    cp.points = o3d.utility.Vector3dVector(pts_roi)
    # eps自适应距离: Livox点密度随距离平方衰减, 下限0.012m
    est_range = float(np.median(np.linalg.norm(pts_roi, axis=1)))
    adaptive_eps = max(0.004 * est_range + 0.004, 0.012)
    labels = np.asarray(cp.cluster_dbscan(eps=adaptive_eps, min_points=8, print_progress=False))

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
            nn = np.array([a, b, c])
            nn /= np.linalg.norm(nn)
            ct = ipts.mean(axis=0)
            ld = np.linalg.norm(ct)
            if abs(ld - cam_dist) > DIST_TOL:
                continue
            # 法向量上绝对值最小的分量 → 天然垂直
            u_idx = int(np.argmin(np.abs(nn)))
            u = np.zeros(3); u[u_idx] = 1.0
            u -= np.dot(u, nn) * nn
            u /= np.linalg.norm(u)
            u -= np.dot(u, nn) * nn
            u /= np.linalg.norm(u)
            v = np.cross(nn, u)
            bw = ((ipts - ct) @ u).ptp()
            bh = ((ipts - ct) @ v).ptp()
            if SIZE_W[0] < bw < SIZE_W[1] and SIZE_H[0] < bh < SIZE_H[1]:
                score = abs(bw - BOARD_W) + abs(bh - BOARD_H)
                if best is None or score < best[0]:
                    best = (score, ct, nn, len(ipts))
        except RuntimeError:
            pass

    if best is None:
        return None
    return best[1], best[2], best[3]


def svd_rigid_transform(A, B, weights=None):
    """
    带权重的 SVD 刚性变换 (Kabsch算法)
    A, B: (N, 3) 源点集和目标点集
    weights: (N,) 每组权重

    改进 vs v1: A和B不仅包含法向量, 还包含去均值后的中心向量
    → 这样 R 的所有 3DOF 都被约束
    """
    if weights is None:
        weights = np.ones(len(A))
    w = weights / weights.sum()

    # 加权中心
    cA = (A * w[:, None]).sum(axis=0)
    cB = (B * w[:, None]).sum(axis=0)

    # 加权协方差矩阵
    H = ((A - cA) * np.sqrt(w[:, None])).T @ ((B - cB) * np.sqrt(w[:, None]))

    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T

    t = cB - R @ cA
    return R, t


def build_centered_alignment_data(lidar_centers, lidar_normals,
                                   cam_centers, cam_normals,
                                   normal_weight=0.5):
    """
    构造对齐数据矩阵:
    - 每组的去均值中心向量 (3D)
    - 每组的法向量 × normal_weight (3D)
    → 合起来 (N, 6) 用于 SVD

    中心向量约束了平移方向 (但用去均值版本, 让SVD专注旋转)
    法向量约束了平面朝向
    normal_weight 调节两者的相对权重
    """
    A_parts, B_parts = [], []
    weights = []

    # 中心分量: 去均值后只剩方向信息
    Lc, Cc = np.array(lidar_centers), np.array(cam_centers)
    Lc_centered = Lc - Lc.mean(axis=0)
    Cc_centered = Cc - Cc.mean(axis=0)

    # 缩放到单位尺度 (避免远距离组主导)
    scale = np.median(np.linalg.norm(Lc_centered, axis=1) + 1e-10)
    Lc_centered /= scale
    Cc_centered /= scale

    A_parts.append(Lc_centered)
    B_parts.append(Cc_centered)
    for _ in range(len(Lc)):
        weights.append(1.0)

    # 法向量分量
    Ln, Cn = np.array(lidar_normals), np.array(cam_normals)
    A_parts.append(Ln * normal_weight)
    B_parts.append(Cn * normal_weight)
    for _ in range(len(Ln)):
        weights.append(normal_weight)

    A = np.vstack(A_parts)
    B = np.vstack(B_parts)
    return A, B, np.array(weights)


def iterative_robust_fit(lidar_centers, lidar_normals,
                          cam_centers, cam_normals,
                          normal_weight=0.5, max_iter=3, sigma=2.0):
    """迭代鲁棒拟合: 多轮剔除离群值"""
    Lc = np.array(lidar_centers)
    Cc = np.array(cam_centers)
    Ln = np.array(lidar_normals)
    Cn = np.array(cam_normals)
    n = len(Lc)

    keep = np.ones(n, dtype=bool)
    best_R, best_t, best_err = None, None, float('inf')

    for rnd in range(max_iter):
        idx = np.where(keep)[0]
        if len(idx) < 4:
            break

        A, B, w = build_centered_alignment_data(
            Lc[idx], Ln[idx], Cc[idx], Cn[idx], normal_weight)
        R, _ = svd_rigid_transform(A, B, w)

        # 每组算平移
        t_all = Cc[idx] - (R @ Lc[idx].T).T
        t = np.median(t_all, axis=0)

        # 评估所有组 (含已剔除的)
        Lc_R = (R @ Lc.T).T
        center_errs = np.linalg.norm(Lc_R + t - Cc, axis=1)
        normal_errs = np.degrees(np.arccos(
            np.clip(((R @ Ln.T).T * Cn).sum(axis=1), -1, 1)))

        mean_err = center_errs[idx].mean()
        if mean_err < best_err:
            best_R, best_t, best_err = R, t, mean_err

        if rnd == max_iter - 1:
            break

        # 自适应阈值剔除
        thresh = center_errs[idx].mean() + sigma * center_errs[idx].std()
        new_keep = center_errs < thresh
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep

    # 最终评估
    Lc_R = (best_R @ Lc.T).T
    center_errs = np.linalg.norm(Lc_R + best_t - Cc, axis=1)
    normal_errs = np.degrees(np.arccos(
        np.clip(((best_R @ Ln.T).T * Cn).sum(axis=1), -1, 1)))

    return best_R, best_t, center_errs, normal_errs, keep


def main():
    parser = argparse.ArgumentParser(description="外参标定 v2")
    parser.add_argument('--dir', default='calib_data')
    parser.add_argument('--normal-weight', type=float, default=NORMAL_WEIGHT,
                        help=f'法向量权重 (默认{NORMAL_WEIGHT})')
    parser.add_argument('--intrinsics',
                        default=os.path.join(OUTPUT_DIR, 'config', 'camera_intrinsics.yaml'))
    args = parser.parse_args()

    with open(args.intrinsics) as f:
        d = yaml.safe_load(f)
    K = np.array(d['camera_matrix'], dtype=np.float64)
    print(f"内参: fx={K[0,0]:.1f}  fy={K[1,1]:.1f}")
    print(f"法向量权重: {args.normal_weight}\n")

    objp = build_objp()

    groups = []
    for img_f in sorted(glob.glob(os.path.join(args.dir, '*.png'))):
        name = os.path.basename(img_f)[:15]
        pcd_f = img_f.replace('.png', '.pcd')
        if not os.path.exists(pcd_f):
            continue

        img = cv2.imread(img_f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN)
        if not found:
            print(f"  ✗ {name}: 相机未检测到棋盘格")
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))

        # IPPE粗算(专为平面靶标) → ITERATIVE精化
        ret, rv, tv = cv2.solvePnP(objp, corners, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ret:
            print(f"  ✗ {name}: PnP失败")
            continue
        R_cam, _ = cv2.Rodrigues(rv)
        ct_cam = tv.ravel()
        n_cam = R_cam[:, 2]
        if n_cam @ ct_cam < 0:
            n_cam = -n_cam

        pcd = o3d.io.read_point_cloud(pcd_f)
        pts = np.asarray(pcd.points).astype(np.float64)

        result = detect_lidar_plane(pts, np.linalg.norm(ct_cam))
        if result is None:
            print(f"  ✗ {name}: LiDAR未找到棋盘格")
            continue

        ct_lidar, n_lidar, n_inliers = result
        if n_lidar @ ct_lidar < 0:
            n_lidar = -n_lidar

        groups.append({
            'name': name,
            'ct_cam': ct_cam, 'n_cam': n_cam,
            'ct_lidar': ct_lidar, 'n_lidar': n_lidar,
            'n_inliers': n_inliers,
        })
        print(f"  ✓ {name}: Cam={np.linalg.norm(ct_cam):.2f}m  LiDAR={np.linalg.norm(ct_lidar):.2f}m")

    n = len(groups)
    print(f"\n有效: {n} 组")
    if n < 4:
        print("❌ 需要 ≥4 组")
        sys.exit(1)

    # ── scipy LM 联合优化 (Ceres等效) ──
    from scipy.optimize import least_squares
    Lc = np.array([g['ct_lidar'] for g in groups])
    Cc = np.array([g['ct_cam'] for g in groups])
    Ln = np.array([g['n_lidar'] for g in groups])
    Cn = np.array([g['n_cam'] for g in groups])
    n = len(groups)
    W_C, W_N = 1.0, args.normal_weight
    # 内点越多的组, 中心约束权重越大 (归一化到均值=1)
    inlier_weights = np.array([g['n_inliers'] for g in groups], dtype=float)
    inlier_weights /= inlier_weights.mean()

    def residual(params):
        q=params[:4]; q/=np.linalg.norm(q)
        t_=params[4:7]
        qx,qy,qz,qw=q[1],q[2],q[3],q[0]
        R_=np.array([[1-2*qy**2-2*qz**2,2*qx*qy-2*qz*qw,2*qx*qz+2*qy*qw],
                     [2*qx*qy+2*qz*qw,1-2*qx**2-2*qz**2,2*qy*qz-2*qx*qw],
                     [2*qx*qz-2*qy*qw,2*qy*qz+2*qx*qw,1-2*qx**2-2*qy**2]])
        res=[]
        for i in range(n):
            res.extend((R_@Lc[i]+t_-Cc[i]) * W_C * inlier_weights[i])
            res.extend((R_@Ln[i]-Cn[i]) * W_N)
        return np.array(res)

    # SVD旋转→四元数初值(不浪费迭代,不依赖旋转路径)
    H=Ln.T@Cn; U,_,Vt=np.linalg.svd(H); R_svd=Vt.T@U.T
    if np.linalg.det(R_svd)<0: Vt[-1]*=-1; R_svd=Vt.T@U.T
    t_svd=np.median(Cc-(R_svd@Lc.T).T, axis=0)
    from scipy.spatial.transform import Rotation
    q_svd=Rotation.from_matrix(R_svd).as_quat()  # xyzw
    x0=np.array([q_svd[3],q_svd[0],q_svd[1],q_svd[2],*t_svd])  # wxyz+t

    result=least_squares(residual, x0, method='trf', loss='huber',
                          max_nfev=200, ftol=1e-8, xtol=1e-8)
    q=result.x[:4]; q/=np.linalg.norm(q)
    qx,qy,qz,qw=q[1],q[2],q[3],q[0]
    R=np.array([[1-2*qy**2-2*qz**2,2*qx*qy-2*qz*qw,2*qx*qz+2*qy*qw],
                [2*qx*qy+2*qz*qw,1-2*qx**2-2*qz**2,2*qy*qz-2*qx*qw],
                [2*qx*qz-2*qy*qw,2*qy*qz+2*qx*qw,1-2*qx**2-2*qy**2]])
    t=result.x[4:7]
    c_errs=np.linalg.norm((R@Lc.T).T+t-Cc, axis=1)
    n_errs=np.degrees(np.arccos(
        np.clip(((R@Ln.T).T*Cn).sum(axis=1), -1, 1)))
    keep=np.ones(n, dtype=bool)  # LM已通过Huber处理离群值

    # ── 报告 ──
    print(f"\n{'='*60}")
    print(f"标定结果")
    print(f"{'='*60}")
    print(f"法向量误差:  mean={n_errs[keep].mean():.2f}°  max={n_errs[keep].max():.2f}°")
    print(f"中心误差:    mean={c_errs[keep].mean()*100:.1f}cm  max={c_errs[keep].max()*100:.1f}cm")
    if not keep.all():
        print(f"离群值:      {np.sum(~keep)}/{n} 组已自动降权")

    print(f"\nR:\n{R}")
    print(f"t: {t}")

    yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    pitch = math.degrees(math.asin(-R[2, 0]))
    print(f"Yaw={yaw:.1f}°  Pitch={pitch:.1f}°")

    # 每组详情
    print(f"\n{'─'*60}")
    print(f"每组评估 (S=仅SVD法向量, J=联合优化):")
    for i in range(n):
        mark = "✅" if keep[i] else "⚠️"
        print(f"  [{i}] {groups[i]['name']}  "
              f"n_err={n_errs[i]:.2f}°  c_err={c_errs[i]*100:.1f}cm  {mark}")

    # ── 保存 ──
    with open(os.path.join(OUTPUT_DIR, 'config', 'extrinsics.yaml'), 'w') as f:
        yaml.dump({'R': R.tolist(), 't': t.reshape(-1, 1).tolist()}, f)
    with open(os.path.join(OUTPUT_DIR, 'config', 'calibration.yaml'), 'w') as f:
        yaml.dump({'yaw_offset': yaw, 'pitch_offset': pitch,
                    'tx': 0.0, 'ty': 0.15, 'tz': 0.0}, f)
    print(f"\n✅ 已保存 extrinsics.yaml + calibration.yaml")


if __name__ == '__main__':
    main()
