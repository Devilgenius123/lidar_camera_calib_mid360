#!/usr/bin/env python3
"""
LiDAR 棋盘格平面检测 — DBSCAN + 竖直面 + 尺寸过滤

用法:
  python3 detect_board_roi.py --pcd calib_data/00_xxx.pcd
  python3 detect_board_roi.py --pcd xxx.pcd --distance 1.0 2.0
"""
import sys, os, argparse, numpy as np, open3d as o3d

OUTPUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOARD_W, BOARD_H = 0.22, 0.18  # 16cm × 12cm


def main():
    parser = argparse.ArgumentParser(description="LiDAR棋盘格检测")
    parser.add_argument('--pcd', required=True)
    parser.add_argument('--azimuth', type=float, nargs=2, default=[-30, 30])
    parser.add_argument('--elevation', type=float, nargs=2, default=[-15, 15])
    parser.add_argument('--distance', type=float, nargs=2, default=[0.5, 2.5])
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()

    # ===== 1. 加载 + ROI =====
    pcd = o3d.io.read_point_cloud(args.pcd)
    pts = np.asarray(pcd.points).astype(np.float64)

    r = np.sqrt(pts[:,0]**2 + pts[:,1]**2 + pts[:,2]**2)
    azi = np.degrees(np.arctan2(pts[:,1], pts[:,0]))
    ele = np.degrees(np.arctan2(pts[:,2], np.sqrt(pts[:,0]**2+pts[:,1]**2+1e-10)))

    roi = ((azi>=args.azimuth[0]) & (azi<=args.azimuth[1]) &
           (ele>=args.elevation[0]) & (ele<=args.elevation[1]) &
           (r>=args.distance[0])     & (r<=args.distance[1]))
    pts_roi = pts[roi]
    print(f"ROI: {len(pts_roi)} 点")

    if len(pts_roi) < 30:
        print("❌ ROI点数太少"); sys.exit(1)

    # ===== 2. DBSCAN 聚类 =====
    cp = o3d.geometry.PointCloud()
    cp.points = o3d.utility.Vector3dVector(pts_roi)
    labels = np.asarray(cp.cluster_dbscan(eps=0.015, min_points=8, print_progress=False))
    n_clusters = labels.max() + 1
    print(f"DBSCAN: {n_clusters} 簇")

    # ===== 3. 找竖直面 + 尺寸匹配 =====
    candidates = []
    for cid in range(n_clusters):
        cl = pts_roi[labels == cid]
        if len(cl) < 20:
            continue
        try:
            clp = o3d.geometry.PointCloud(); clp.points = o3d.utility.Vector3dVector(cl)
            pm, inl = clp.segment_plane(0.005, 3, 200)
        except RuntimeError:
            continue
        inl = np.asarray(inl)
        if len(inl) < 15:
            continue
        inl_pts = cl[inl]

        a,b,c,d = pm; n = np.array([a,b,c]); n /= np.linalg.norm(n)
        ct = inl_pts.mean(axis=0)

        # 测尺寸
        u = np.array([1.,0.,0.])
        if abs(np.dot(u,n))>0.9: u=np.array([0.,1.,0.])
        u -= np.dot(u,n)*n; u /= np.linalg.norm(u); v=np.cross(n,u)
        w,h = ((inl_pts-ct) @ u).ptp(), ((inl_pts-ct) @ v).ptp()

        # 竖直面 + 尺寸 10-25cm
        if abs(n[2]) > 0.4:   # 不是竖直面
            continue
        if not (0.08 < w < 0.28 and 0.07 < h < 0.22):
            continue

        dist = np.linalg.norm(ct)
        az = np.degrees(np.arctan2(ct[1], ct[0]))
        el = np.degrees(np.arctan2(ct[2], np.sqrt(ct[0]**2+ct[1]**2+1e-10)))
        candidates.append((cid, dist, az, el, w, h, len(inl_pts), ct, n, inl_pts))

    if not candidates:
        print("❌ 未找到竖直棋盘格平面")
        sys.exit(1)

    # 取最接近 16×12cm 的
    best = min(candidates, key=lambda x: abs(x[4]-BOARD_W)+abs(x[5]-BOARD_H))
    cid, dist, az, el, w, h, np_, ct, n, inl_pts = best

    print(f"\n✅ 棋盘格检测成功")
    print(f"  3D中心:  [{ct[0]:.4f}, {ct[1]:.4f}, {ct[2]:.4f}]")
    print(f"  距离:    {dist:.3f} m")
    print(f"  方位:    {az:.1f}°  俯仰: {el:.1f}°")
    print(f"  尺寸:    {w*100:.1f}cm × {h*100:.1f}cm")
    print(f"  内点:    {np_}")

    # 紧密ROI
    azi_inl = np.degrees(np.arctan2(inl_pts[:,1], inl_pts[:,0]))
    ele_inl = np.degrees(np.arctan2(inl_pts[:,2],
                          np.sqrt(inl_pts[:,0]**2+inl_pts[:,1]**2+1e-10)))
    d_inl = np.sqrt(inl_pts[:,0]**2+inl_pts[:,1]**2+inl_pts[:,2]**2)
    print(f"\n  紧密ROI(--azimuth {azi_inl.min():.0f} {azi_inl.max():.0f} "
          f"--elevation {ele_inl.min():.0f} {ele_inl.max():.0f} "
          f"--distance {d_inl.min():.2f} {d_inl.max():.2f})")

    if args.save:
        pp = o3d.geometry.PointCloud(); pp.points = o3d.utility.Vector3dVector(inl_pts)
        o3d.io.write_point_cloud(os.path.join(OUTPUT_DIR, 'board_plane.pcd'), pp)
        print(f"\n  保存: board_plane.pcd")


if __name__ == '__main__':
    main()
