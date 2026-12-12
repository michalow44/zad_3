import math
from collections import deque
import numpy as np
import rclpy
import sys
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid
from nav_msgs.msg import Odometry

from tf_transformations import euler_from_quaternion
from geometry_msgs.msg import TransformStamped
from tf2_ros import Buffer, TransformListener, TransformException, ExtrapolationException
from tf2_ros import TransformBroadcaster
from scipy.spatial import cKDTree

def bresenham(x0, y0, x1, y1):
    cells = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        cells.append((x0, y0))
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy
    return cells

def icp(src, tree, dst, iters=15, max_dist=0.3, min_pairs=40):
    """Point-to-point ICP. src (N,2) -> dst (tree zbudowane na dst). Zwraca (R, t, rmse, pairs) lub None."""
    R_tot = np.eye(2)
    t_tot = np.zeros(2)
    cur = src
    rmse, pairs = 0.0, 0
    for _ in range(iters):
        d, i = tree.query(cur)
        m = d < max_dist
        pairs = int(m.sum())
        if pairs < min_pairs:
            return None
        p, q = cur[m], dst[i[m]]
        cp, cq = p.mean(axis=0), q.mean(axis=0)
        U, _, Vt = np.linalg.svd((p - cp).T @ (q - cq))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1
            R = Vt.T @ U.T
        t = cq - R @ cp
        cur = cur @ R.T + t
        R_tot, t_tot = R @ R_tot, R @ t_tot + t
        rmse = float(np.sqrt(np.mean(d[m] ** 2)))
        if np.linalg.norm(t) < 1e-3 and abs(math.atan2(R[1, 0], R[0, 0])) < 1e-3:
            break
    return R_tot, t_tot, rmse, pairs

def pol2cart(r, phi):
    x = r * math.cos(phi)
    y = r * math.sin(phi)
    return (x, y)

class SLAM(Node):
    def __init__(self,robot_nr):
        super().__init__('slam_node')

        self.nr = robot_nr

        self.width_m = 20.0
        self.height_m = 20.0
        self.resolution = 0.05

        self.grid_width = int(round(self.width_m / self.resolution))
        self.grid_height = int(round(self.height_m / self.resolution))

        # Robot starts around (3, -1) in odom, walls reach x~9, y~-8..7
        self.origin_x = -8.0
        self.origin_y = -12.0

        self.log_odds_grid = np.zeros((self.grid_height, self.grid_width), dtype=np.float32)
        self.visited_mask = np.zeros((self.grid_height, self.grid_width), dtype=bool)

        self.l_occ = 0.8     # update: l = l + locc
        self.l_free = 0.4    # update: l = l - l_free
        self.l_min = -5.0    # Lower bound
        self.l_max = 5.0     # Upper bound

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0

        self.angular_vel_z = 0.0

        self._odom_sub = self.create_subscription(Odometry, f'/pioneer{self.nr}/odom', self.odom_vel_callback, 10)
        self._scan_sub = self.create_subscription(LaserScan, f'/pioneer{self.nr}/scan', self.scan_callback, 10)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)  # own thread: TF is received while scan_callback waits
        # Korekta map->odom (x, y, theta) wyliczana przez ICP scan-to-map
        self.corr = np.zeros(3)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.create_timer(0.05, self.publish_map_odom)
        self.icp_enabled = True
        self.icp_min_occ = 200          # min. liczba zajętych komórek, by zacząć dopasowywanie
        self.icp_max_corr = (0.25, 0.25)  # maks. korekta na skan: [m], [rad]
        self.map_tree = None
        self.map_pts = None
        self.scans_since_tree = 0

        map_qos = QoSProfile(
            depth=1,                                        # Keep only last map
            durability=DurabilityPolicy.TRANSIENT_LOCAL,    # Store last map for subscribers joining later
            reliability=ReliabilityPolicy.RELIABLE          # Make sure map was received
        )
        self._map_pub = self.create_publisher(OccupancyGrid, '/map_slam', map_qos)

        dt = 0.5
        self.timer = self.create_timer(dt, self.publish_map)

        # Skany czekają w kolejce na transformację z TF (stempel skanu zwykle wyprzedza
        # ostatni TF z odometrii o kilka ms, więc lookup od razu w callbacku się nie uda).
        self.scan_queue = deque(maxlen=200)
        self.max_scan_wait = 3.0   # [s] po tylu sekundach bez TF skan jest odrzucany
        self.queue_timer = self.create_timer(0.02, self.process_queue)

        self.get_logger().info('SLAM node started')

    def _map2grid(self, x, y):
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def _is_in_map(self, x, y):
        if (x >= 0 and x < self.grid_width) and (y >= 0 and y < self.grid_height):
            return True
        return False 

    def publish_map_odom(self):
        cx, cy, cth = self.corr
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'map'
        t.child_frame_id = f'pioneer{self.nr}/odom'
        t.transform.translation.x = float(cx)
        t.transform.translation.y = float(cy)
        t.transform.rotation.z = math.sin(cth / 2.0)
        t.transform.rotation.w = math.cos(cth / 2.0)
        self.tf_broadcaster.sendTransform(t)

    def _update_map_tree(self):
        ys, xs = np.nonzero(self.log_odds_grid > 1.0)
        if len(xs) < self.icp_min_occ:
            self.map_tree = None
            return
        self.map_pts = np.c_[self.origin_x + (xs + 0.5) * self.resolution,
                             self.origin_y + (ys + 0.5) * self.resolution]
        self.map_tree = cKDTree(self.map_pts)

    def odom_vel_callback(self, msg: Odometry):
        self.angular_vel_z = msg.twist.twist.angular.z

    def scan_callback(self, msg: LaserScan):
        self.scan_queue.append((msg, self.angular_vel_z))

    def process_queue(self):
        while self.scan_queue:
            msg, wz = self.scan_queue[0]
            try:
                t = self.tf_buffer.lookup_transform(f'pioneer{self.nr}/odom', msg.header.frame_id, msg.header.stamp)
            except ExtrapolationException as ex:
                age = (self.get_clock().now() - rclpy.time.Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
                if 'future' in str(ex) and age < self.max_scan_wait:
                    return          # TF jeszcze nie dotarł - spróbuj później
                self.get_logger().warn(f'Skan odrzucony (brak TF): {ex}', throttle_duration_sec=2.0)
                self.scan_queue.popleft()
                continue
            except TransformException as ex:
                self.get_logger().warn(f'Oczekiwanie na transformację TF2: {ex}', throttle_duration_sec=2.0)
                self.scan_queue.popleft()
                continue
            self.scan_queue.popleft()
            self.integrate_scan(msg, t, wz)

    def integrate_scan(self, msg: LaserScan, t, angular_vel_z):
        # Poza lidara w odom -> poza w map (korekta z ICP)
        ox = t.transform.translation.x
        oy = t.transform.translation.y
        q = t.transform.rotation
        _, _, odom_yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        cx0, cy0, cth0 = self.corr
        c, s_ = math.cos(cth0), math.sin(cth0)
        lidar_x = c * ox - s_ * oy + cx0
        lidar_y = s_ * ox + c * oy + cy0
        lidar_yaw = odom_yaw + cth0

        ranges = np.asarray(msg.ranges, dtype=np.float64)
        n = len(ranges)
        phis = msg.angle_min + np.arange(n) * msg.angle_increment
        valid = ~np.isnan(ranges) & (ranges >= msg.range_min)
        idx = np.nonzero(valid)[0]
        if idx.size == 0:
            return
        r = ranges[idx]
        hit = r <= msg.range_max
        r = np.minimum(r, msg.range_max)

        # Deskew: kąt obrotu robota w trakcie skanu
        global_phi = lidar_yaw + phis[idx] + angular_vel_z * idx * msg.time_increment
        end_x = lidar_x + r * np.cos(global_phi)
        end_y = lidar_y + r * np.sin(global_phi)
        # Scan-to-map ICP: korekta pozy względem dotychczasowej mapy
        if self.icp_enabled:
            self.scans_since_tree += 1
            if self.map_tree is None or self.scans_since_tree >= 5:
                self._update_map_tree()
                self.scans_since_tree = 0
            if self.map_tree is not None and hit.sum() > 50:
                src = np.c_[end_x[hit], end_y[hit]][::2]
                res = icp(src, self.map_tree, self.map_pts)
                if res is not None:
                    R, tr, rmse, pairs = res
                    dth = math.atan2(R[1, 0], R[0, 0])
                    if np.linalg.norm(tr) < self.icp_max_corr[0] and abs(dth) < self.icp_max_corr[1]:
                        # nowa korekta = dT o corr; przekształć też aktualną pozę i punkty
                        p = R @ np.array([lidar_x, lidar_y]) + tr
                        lidar_x, lidar_y = float(p[0]), float(p[1])
                        e = np.c_[end_x, end_y] @ R.T + tr
                        end_x, end_y = e[:, 0], e[:, 1]
                        c0 = R @ self.corr[:2] + tr
                        self.corr = np.array([c0[0], c0[1], self.corr[2] + dth])

        gx, gy = self._map2grid(lidar_x, lidar_y)
        gx_end = np.floor((end_x - self.origin_x) / self.resolution).astype(int)
        gy_end = np.floor((end_y - self.origin_y) / self.resolution).astype(int)

        # Wektorowy "Bresenham": próbkowanie każdego promienia co 1 komórkę (oś dominująca)
        steps = np.maximum(np.abs(gx_end - gx), np.abs(gy_end - gy))   # liczba komórek wolnych (bez ostatniej)
        total = int(steps.sum())
        if total > 0:
            ray = np.repeat(np.arange(idx.size), steps)
            k = np.arange(total) - np.repeat(np.cumsum(steps) - steps, steps)
            t = k / steps[ray]
            cx = np.round(gx + (gx_end[ray] - gx) * t).astype(int)
            cy = np.round(gy + (gy_end[ray] - gy) * t).astype(int)
            m = (cx >= 0) & (cx < self.grid_width) & (cy >= 0) & (cy < self.grid_height)
            cx, cy = cx[m], cy[m]
            free = np.zeros_like(self.log_odds_grid)
            np.add.at(free, (cy, cx), self.l_free)
            self.log_odds_grid -= free
            self.visited_mask[cy, cx] = True

        # Last cell (przeszkoda)
        ex, ey = gx_end[hit], gy_end[hit]
        m = (ex >= 0) & (ex < self.grid_width) & (ey >= 0) & (ey < self.grid_height)
        ex, ey = ex[m], ey[m]
        occ = np.zeros_like(self.log_odds_grid)
        np.add.at(occ, (ey, ex), self.l_occ)
        self.log_odds_grid += occ
        self.visited_mask[ey, ex] = True

        np.clip(self.log_odds_grid, self.l_min, self.l_max, out=self.log_odds_grid)

    def publish_map(self):
        # Convert log_odds to probability
        probs = 1.0 / (1.0 + np.exp(-self.log_odds_grid))

        # Scale tp OccupancyGrid range [0-100]
        occ_data = np.round(probs * 100.0).astype(np.int8)

        # Not visited cells
        occ_data[~self.visited_mask] = -1

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'

        msg.info.resolution = self.resolution
        msg.info.width = self.grid_width
        msg.info.height = self.grid_height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0

        # Convert grid to OccupancyGrid data format (flat vector)
        msg.data = occ_data.flatten().tolist()
        self._map_pub.publish(msg)

def main(args=None):
    if len(sys.argv) < 2:
        sys.stderr.write(f'Użycie: python3 {sys.argv[0]} <numer_robota>\n')
        sys.exit(1)
    
    rclpy.init(args=args)
    node = SLAM(sys.argv[1])

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
            pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()