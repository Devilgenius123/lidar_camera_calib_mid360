#!/usr/bin/env python3
"""
标定数据采集 (纯命令行, 无 OpenCV 显示)
  - 自动启动 Livox Mid-360
  - MVS SDK 拍照
  - 按 Enter 采集一组 (累积N帧点云 + 1张照片)

用法:
  MVCAM_COMMON_RUNENV=/opt/MVS/lib python3 ~/pole_ws/camera_calib/scripts/capture_lidar_camera.py

  --accumulate 20   累积帧数 (默认20)
  --dir ~/pole_ws/camera_calib/calib_test  输出目录
"""
import sys, os, time, struct, argparse
import subprocess
import signal
import threading
import numpy as np
import cv2

sys.path.insert(0, os.path.expanduser("~/pole_ws/hmi"))
from hik_camera import HikCamera

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2

OUTPUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIB_DIR = os.path.join(OUTPUT_DIR, "calib_test")

ROS2_SETUP = (
    "export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH && "
    "source /opt/ros/humble/setup.bash && "
    "source ~/ros2_ws/install/setup.bash && "
    "source ~/pole_ws/install/setup.bash"
)


class LidarSubscriber(Node):
    def __init__(self):
        super().__init__('calib_capture')
        self.latest_points = None
        self.frame_count = 0
        self.sub = self.create_subscription(
            PointCloud2, '/livox/lidar', self._cb, 10)

    def _cb(self, msg):
        n = len(msg.data) // msg.point_step
        pts = np.zeros((n, 3), dtype=np.float32)
        off = {f.name: f.offset for f in msg.fields}
        ps = msg.point_step
        xo, yo, zo = off.get('x', 0), off.get('y', 4), off.get('z', 8)
        for i in range(n):
            b = i * ps
            pts[i] = [struct.unpack_from('<f', msg.data, b + o)[0]
                      for o in (xo, yo, zo)]
        self.latest_points = pts
        self.frame_count += 1

    def has_data(self):
        return self.latest_points is not None and len(self.latest_points) > 100

    def accumulate(self, n_frames: int, dt: float = 0.05) -> np.ndarray:
        """累积 n_frames 帧, 每帧间隔 dt 秒"""
        all_pts = []
        for _ in range(n_frames):
            before = self.frame_count
            while self.frame_count == before:
                rclpy.spin_once(self, timeout_sec=0.01)
            if self.has_data():
                all_pts.append(self.latest_points.copy())
            time.sleep(dt)
        if not all_pts:
            return None
        return np.vstack(all_pts)


def start_lidar():
    cmd = f"{ROS2_SETUP} && ros2 launch livox_ros_driver2 msg_MID360_launch.py"
    proc = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid
    )
    return proc


def main():
    parser = argparse.ArgumentParser(description="标定数据采集 (纯命令行)")
    parser.add_argument('--accumulate', type=int, default=20,
                        help="累积 LiDAR 帧数 (默认 20)")
    parser.add_argument('--dir', default=CALIB_DIR,
                        help=f"输出目录 (默认: {CALIB_DIR})")
    args = parser.parse_args()

    out_dir = args.dir
    os.makedirs(out_dir, exist_ok=True)
    n_acc = args.accumulate

    # ==== 1. LiDAR ====
    print("=" * 50)
    print("  标定数据采集")
    print("=" * 50)
    print("[1/2] 启动 LiDAR...")
    lidar_proc = start_lidar()

    rclpy.init()
    node = LidarSubscriber()
    print("      等待点云...")
    for i in range(200):
        rclpy.spin_once(node, timeout_sec=0.05)
        if node.has_data():
            print(f"      ✅ LiDAR 就绪 ({len(node.latest_points)} 点/帧)")
            break
        if i % 40 == 0:
            print("       ...")
    else:
        print("      ❌ LiDAR 超时")
        node.destroy_node()
        rclpy.shutdown()
        os.killpg(os.getpgid(lidar_proc.pid), signal.SIGTERM)
        sys.exit(1)

    # ==== 2. 相机 ====
    print("[2/2] 启动相机...")
    cam = HikCamera()
    if not cam.open():
        print("      ❌ 相机打不开")
        sys.exit(1)
    cam.start_grabbing()
    cam.set_exposure_auto(False)
    cam.set_gain_auto(False)
    cam.set_exposure_time(120000.0)   # 80ms
    cam.set_gain(12.0)               # 8dB
    print("      ✅ 相机就绪 (120ms / 12dB)")
    print()

    # ==== 3. 采集 ====
    print(f"配置: 累积 {n_acc} 帧/组 → {out_dir}/")
    print()
    print("  操作: Enter = 采集  |  q = 退出")
    print("  提示: 把相机对准墙角/建筑棱线")
    print("        每组换不同位置, 拍 5-10 组")
    print()

    count = 0

    def shutdown():
        print("\n关闭...")
        cam.stop_grabbing()
        cam.close()
        node.destroy_node()
        rclpy.shutdown()
        os.killpg(os.getpgid(lidar_proc.pid), signal.SIGTERM)
        lidar_proc.wait()

    # 输入线程 (不阻塞 ROS spin)
    user_input = [None]

    def input_thread():
        while True:
            try:
                user_input[0] = input()
            except (EOFError, OSError):
                break

    t = threading.Thread(target=input_thread, daemon=True)
    t.start()

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            pts = node.latest_points
            pts_n = len(pts) if pts is not None and len(pts) > 100 else 0

            if user_input[0] is not None:
                cmd = user_input[0].strip().lower()
                user_input[0] = None

                if cmd == 'q' or cmd == 'quit' or cmd == 'exit':
                    break
                elif cmd == '' or cmd == 'a':
                    if pts_n == 0:
                        print("  ⚠️ 无点云数据, 重试")
                        continue

                    print(f"  📷 采集中 (累积 {n_acc} 帧)...", end='', flush=True)

                    # 先累积点云再拍照 (保证同时性)
                    acc_pts = node.accumulate(n_acc)
                    frame = cam.get_frame(timeout_ms=500)

                    if acc_pts is not None and frame is not None:
                        stamp = time.strftime("%Y%m%d_%H%M%S")
                        img_path = os.path.join(out_dir, f"{count:02d}_{stamp}.png")
                        pcd_path = os.path.join(out_dir, f"{count:02d}_{stamp}.pcd")

                        cv2.imwrite(img_path, frame)

                        import open3d as o3d
                        pcd = o3d.geometry.PointCloud()
                        pcd.points = o3d.utility.Vector3dVector(acc_pts[:, :3])
                        o3d.io.write_point_cloud(pcd_path, pcd)

                        count += 1
                        print(f"\r  ✅ [{count}] {len(acc_pts)} 点 → {os.path.basename(img_path)}")
                    else:
                        pts_ok = acc_pts is not None
                        img_ok = frame is not None
                        print(f"\r  ❌ 失败: 点云={'OK' if pts_ok else 'MISS'} 图像={'OK' if img_ok else 'MISS'}")

            # 实时状态
            status = f"\r  点云: {pts_n:>6} 点  |  Enter=采集({count})  q=退出  "
            print(status, end='', flush=True)
            time.sleep(0.05)

    except KeyboardInterrupt:
        pass
    finally:
        shutdown()

    print(f"\n✅ 共保存 {count} 组 → {out_dir}/")


if __name__ == "__main__":
    main()
