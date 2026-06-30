#!/usr/bin/env python3
"""
外参验证: LiDAR 板子中心投影到相机图像

用法:
  python3 ~/pole_ws/camera_calib/scripts/verify_calibration.py

输出: verify_overlay.jpg
"""
import cv2, numpy as np, yaml, open3d as o3d, glob, os

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(SCRIPT_DIR, 'calib_data')
PATTERN = (10, 8)
SQUARE_SIZE = 0.020
ROI_AZ = (-25, 20)
ROI_EL = (-15, 25)
ROI_DIST = (0.2, 3.5)


def main():
    intr_file = os.path.join(SCRIPT_DIR, 'config', 'camera_intrinsics.yaml')
    extr_file = os.path.join(SCRIPT_DIR, 'config', 'extrinsics.yaml')
    out_file = os.path.join(SCRIPT_DIR, 'verify_overlay.jpg')

    for f, name in [(intr_file, '内参'), (extr_file, '外参')]:
        if not os.path.exists(f):
            print(f"❌ 缺少 {name}: {f}")
            return

    with open(intr_file) as f:
        d = yaml.safe_load(f)
    K = np.array(d['camera_matrix'], dtype=np.float64)
    D = np.array(d['distortion'], dtype=np.float64).reshape(1, -1)
    w, h = d['image_width'], d['image_height']
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    with open(extr_file) as f:
        ext = yaml.safe_load(f)
    R = np.array(ext['R'])
    t_vec = np.array(ext['t']).ravel()
    rv, _ = cv2.Rodrigues(R)

    objp = np.zeros((80, 3), np.float32)
    objp[:, :2] = np.mgrid[0:10, 0:8].T.reshape(-1, 2) * SQUARE_SIZE
    objp[:, 0] -= objp[:, 0].mean()
    objp[:, 1] -= objp[:, 1].mean()

    img_files = sorted(glob.glob(os.path.join(DATA_DIR, '*.png')))
    if not img_files:
        print(f"❌ {DATA_DIR}/ 无数据")
        return

    rows = []
    for img_f in img_files:
        pcd_f = img_f.replace('.png', '.pcd')
        name = os.path.basename(img_f)[:15]

        rgb = cv2.imread(img_f)
        if rgb is None:
            rows.append(np.zeros((300, 400, 3), dtype=np.uint8))
            continue

        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, PATTERN)
        if not found:
            rows.append(cv2.resize(rgb, (400, 300)))
            continue

        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        c2d = corners.reshape(-1, 2)

        # 裁切区域
        u0 = max(0, int(c2d[:, 0].min() - 120))
        u1 = min(w, int(c2d[:, 0].max() + 120))
        v0 = max(0, int(c2d[:, 1].min() - 120))
        v1 = min(h, int(c2d[:, 1].max() + 120))

        # 绿框: 相机角点
        ncol, nrow = 10, 8
        for pt in c2d:
            cv2.circle(rgb, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)
        for i in range(ncol):
            cv2.line(rgb,
                     tuple(c2d[i].astype(int)),
                     tuple(c2d[i + ncol * (nrow - 1)].astype(int)),
                     (0, 255, 0), 2)
        for j in range(nrow):
            cv2.line(rgb,
                     tuple(c2d[j * ncol].astype(int)),
                     tuple(c2d[j * ncol + ncol - 1].astype(int)),
                     (0, 255, 0), 2)

        # 蓝十字: LiDAR 板子中心 (通过外参投影)
        # 先用 solvePnP 得到板子在相机坐标系的位置
        ret, rv_cam, tv_cam = cv2.solvePnP(objp, corners, K, None,
                                             flags=cv2.SOLVEPNP_ITERATIVE)
        if ret:
            ct_cam = tv_cam.ravel()
            cam_dist = np.linalg.norm(ct_cam)

            # LiDAR 找板子
            if os.path.exists(pcd_f):
                pcd = o3d.io.read_point_cloud(pcd_f)
                pts = np.asarray(pcd.points).astype(np.float64)
                r_pts = np.sqrt(pts[:, 0]**2 + pts[:, 1]**2 + pts[:, 2]**2)
                azi = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
                ele = np.degrees(np.arctan2(pts[:, 2],
                                  np.sqrt(pts[:, 0]**2 + pts[:, 1]**2 + 1e-10)))
                pts_roi = pts[(azi >= ROI_AZ[0]) & (azi <= ROI_AZ[1]) &
                              (ele >= ROI_EL[0]) & (ele <= ROI_EL[1]) &
                              (r_pts >= ROI_DIST[0]) & (r_pts <= ROI_DIST[1])]
                if len(pts_roi) > 20:
                    cp = o3d.geometry.PointCloud()
                    cp.points = o3d.utility.Vector3dVector(pts_roi)
                    labels = np.asarray(cp.cluster_dbscan(
                        eps=0.012, min_points=8, print_progress=False))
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
                            a, b, c, d_ = pm
                            nn = np.array([a, b, c])
                            nn /= np.linalg.norm(nn)
                            ct = ipts.mean(axis=0)
                            ld = np.linalg.norm(ct)
                            if abs(ld - cam_dist) > 0.8:
                                continue
                            uu = np.array([1., 0., 0.])
                            if abs(np.dot(uu, nn)) > 0.9:
                                uu = np.array([0., 1., 0.])
                            uu -= np.dot(uu, nn) * nn
                            uu /= np.linalg.norm(uu)
                            vv = np.cross(nn, uu)
                            bw = ((ipts - ct) @ uu).ptp()
                            bh = ((ipts - ct) @ vv).ptp()
                            if 0.10 < bw < 0.45 and 0.08 < bh < 0.40:
                                s = abs(bw - 0.22) + abs(bh - 0.18)
                                if best is None or s < best[0]:
                                    best = (s, ct)
                        except RuntimeError:
                            pass
                    if best is not None:
                        lidar_ct = best[1]
                        lp2d, _ = cv2.projectPoints(
                            lidar_ct.reshape(1, 3).astype(np.float32),
                            rv, t_vec, K, D)
                        lu, lv = lp2d.reshape(-1)[:2]
                        if 0 <= lu < w and 0 <= lv < h:
                            cv2.drawMarker(rgb, (int(lu), int(lv)),
                                           (255, 0, 0), cv2.MARKER_CROSS, 25, 3)
                            cv2.circle(rgb, (int(lu), int(lv)), 25, (255, 0, 0), 2)

        cv2.putText(rgb, name, (u0, v0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
        crop = rgb[v0:v1, u0:u1]
        rows.append(cv2.resize(crop, (400, 300)) if crop.size > 0
                    else np.zeros((300, 400, 3), dtype=np.uint8))

    while len(rows) % 3:
        rows.append(np.zeros((300, 400, 3), dtype=np.uint8))
    mosaic = np.vstack([np.hstack(rows[i:i + 3]) for i in range(0, len(rows), 3)])
    cv2.imwrite(out_file, mosaic, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"✅ {out_file}  ({mosaic.shape[1]}x{mosaic.shape[0]})")
    print(f"  绿框=相机角点  蓝大圈=LiDAR板子中心  蓝圈在绿框内=标定正确")


if __name__ == '__main__':
    main()
