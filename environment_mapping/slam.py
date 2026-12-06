import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import OccupancyGrid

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

def pol2cart(r, phi):
    x = r * math.cos(phi)
    y = r * math.sin(phi)
    return (x, y)

class SLAM(Node):
    def __init__(self):
        super().__init__('slam_node')

        self.declare_parameter('width_m', 10.0)       # Map width [m]
        self.declare_parameter('height_m', 10.0)      # Map height [m]
        self.declare_parameter('resolution', 0.05)    # Grid size [m]
        self.declare_parameter('lidar_offset_x', 0.0)    
        self.declare_parameter('lidar_offset_y', 0.0)    

        self.width_m = self.get_parameter('width_m').get_parameter_value().double_value
        self.height_m = self.get_parameter('height_m').get_parameter_value().double_value
        self.resolution = self.get_parameter('resolution').get_parameter_value().double_value
        self.lidar_offset_x = self.get_parameter('lidar_offset_x').get_parameter_value().double_value
        self.lidar_offset_y = self.get_parameter('lidar_offset_y').get_parameter_value().double_value

        self.grid_width = int(round(self.width_m / self.resolution))
        self.grid_height = int(round(self.height_m / self.resolution))

        self.origin_x = -self.width_m / 2.0
        self.origin_y = -self.height_m / 2.0

        self.log_odds_grid = np.zeros((self.grid_height, self.grid_width), dtype=np.float32)
        self.visited_mask = np.zeros((self.grid_height, self.grid_width), dtype=bool)

        self.l_occ = 0.8     # update: l = l + locc
        self.l_free = 0.4    # update: l = l - l_free
        self.l_min = -5.0    # Lower bound
        self.l_max = 5.0     # Upper bound

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0

        self._scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

        map_qos = QoSProfile(
            depth=1,                                        # Keep only last map
            durability=DurabilityPolicy.TRANSIENT_LOCAL,    # Store last map for subscribers joining later
            reliability=ReliabilityPolicy.RELIABLE          # Make sure map was received
        )
        self._map_pub = self.create_publisher(OccupancyGrid, '/map', map_qos)

        dt = 0.5
        self.timer = self.create_timer(dt, self.publish_map)

        self.get_logger().info('SLAM node started')

    def _map2grid(self, x, y):
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def _is_in_map(self, x, y):
        if (x >= 0 and x < self.grid_width) and (y >= 0 and y < self.grid_height):
            return True
        return False 

    def scan_callback(self, msg: LaserScan):
        phi = msg.angle_min
        phi_step = msg.angle_increment 

        gx, gy = self._map2grid(self.robot_x + self.lidar_offset_x, self.robot_y + self.lidar_offset_y)

        for r in msg.ranges:
            # Check if range is valid
            if math.isnan(r) or r < msg.range_min:
                phi += phi_step
                continue

            # Check if ray hit the obstacle
            hit_obstacle = True if r <= msg.range_max else False
            
            clipped_r = np.clip(r, msg.range_min, msg.range_max)

            global_phi = self.robot_theta + phi
            rx, ry = pol2cart(clipped_r, global_phi)
            end_x = self.robot_x + self.lidar_offset_x + rx
            end_y = self.robot_y + self.lidar_offset_y + ry
            gx_end, gy_end = self._map2grid(end_x, end_y)
            
            ray_cells = bresenham(gx, gy, gx_end, gy_end)

            # Empty cells
            for cx, cy in ray_cells[:-1]:
                if self._is_in_map(cx, cy):
                    l = self.log_odds_grid[cy, cx] - self.l_free
                    self.log_odds_grid[cy, cx] = np.clip(l, self.l_min, self.l_max)
                    self.visited_mask[cy, cx] = True

            # Last cell
            if hit_obstacle and self._is_in_map(gx_end, gy_end):
                l = self.log_odds_grid[gy_end, gx_end] + self.l_occ
                self.log_odds_grid[gy_end, gx_end] = np.clip(l, self.l_min, self.l_max)
                self.visited_mask[gy_end, gx_end] = True

            phi = phi + phi_step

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