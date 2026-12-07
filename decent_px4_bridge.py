#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleStatus, VehicleOdometry
import math


class DecentPX4Bridge(Node):
    def __init__(self):
        super().__init__('decent_px4_bridge')

        self.declare_parameter('uav_id', 0)
        self.declare_parameter('px4_ns', '/uav_1')
        self.declare_parameter('alt_m', 2.5)

        self.uav_id = int(self.get_parameter('uav_id').value)
        self.px4_ns = str(self.get_parameter('px4_ns').value)
        self.ros_ns = f'/uav{self.uav_id}'
        self.alt_ned = -float(self.get_parameter('alt_m').value)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.ocm_pub = self.create_publisher(OffboardControlMode, f'{self.px4_ns}/fmu/in/offboard_control_mode', qos)
        self.sp_pub = self.create_publisher(TrajectorySetpoint, f'{self.px4_ns}/fmu/in/trajectory_setpoint', qos)
        self.cmd_pub = self.create_publisher(VehicleCommand, f'{self.px4_ns}/fmu/in/vehicle_command', qos)

        self.create_subscription(VehicleStatus, f'{self.px4_ns}/fmu/out/vehicle_status_v4', self.status_cb, qos)
        self.create_subscription(VehicleOdometry, f'{self.px4_ns}/fmu/out/vehicle_odometry', self.odom_cb, qos)
        self.create_subscription(PoseStamped, f'{self.ros_ns}/target_pose', self.target_cb, 10)

        self.armed = False
        self.nav_state = -1
        self.ned_x = self.ned_y = self.ned_z = 0.0
        self.roll = self.pitch = 0.0
        self.odom_ok = False

        self.sp_ned_x = 0.0
        self.sp_ned_y = 0.0
        self.sp_yaw_ned = 0.0
        self.last_target_time = self.get_clock().now()
        self.counter = 0

        self.timer = self.create_timer(0.05, self.timer_cb)  # 20 Hz
        self.get_logger().info(
            f"[Bridge UAV_{self.uav_id}] Active on {self.px4_ns} <-> {self.ros_ns} (z={-self.alt_ned:.1f}m)"
        )

    def status_cb(self, msg):
        self.armed = (msg.arming_state == 2)
        self.nav_state = msg.nav_state

    def odom_cb(self, msg):
        self.ned_x = float(msg.position[0])
        self.ned_y = float(msg.position[1])
        self.ned_z = float(msg.position[2])

        q0, q1, q2, q3 = float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        self.roll = math.atan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
        self.pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q0 * q2 - q3 * q1))))

        if not self.odom_ok:
            self.sp_ned_x, self.sp_ned_y = self.ned_x, self.ned_y
            self.odom_ok = True

    def target_cb(self, msg):
        self.sp_ned_x = float(msg.pose.position.y)
        self.sp_ned_y = float(msg.pose.position.x)
        yaw_enu = float(msg.pose.orientation.z)
        self.sp_yaw_ned = math.atan2(math.sin(math.pi / 2.0 - yaw_enu),
                                     math.cos(math.pi / 2.0 - yaw_enu))
        self.last_target_time = self.get_clock().now()

    def send_cmd(self, sys_id, command, p1=0.0, p2=0.0):
        msg = VehicleCommand()
        msg.command = command
        msg.param1 = float(p1)
        msg.param2 = float(p2)
        msg.target_system = sys_id
        msg.target_component = 1
        msg.source_system = 255
        msg.source_component = 1
        msg.from_external = True
        msg.timestamp = int(self.get_clock().now().nanoseconds // 1000)
        self.cmd_pub.publish(msg)

    def timer_cb(self):
        now = self.get_clock().now()
        ts = int(now.nanoseconds // 1000)

        ocm = OffboardControlMode()
        ocm.position = True
        ocm.velocity = False
        ocm.timestamp = ts
        self.ocm_pub.publish(ocm)

        sp = TrajectorySetpoint()
        if self.odom_ok:
            stale = (now - self.last_target_time).nanoseconds * 1e-9 > 1.0
            unstable = (-self.ned_z < 2.0 and self.armed) or abs(self.roll) > 0.26 or abs(self.pitch) > 0.26
            if stale or unstable:
                tx, ty = self.ned_x, self.ned_y
            else:
                dx = self.sp_ned_x - self.ned_x
                dy = self.sp_ned_y - self.ned_y
                dist = math.hypot(dx, dy)
                max_carrot = 0.85
                if dist > max_carrot:
                    tx = self.ned_x + (dx / dist) * max_carrot
                    ty = self.ned_y + (dy / dist) * max_carrot
                else:
                    tx, ty = self.sp_ned_x, self.sp_ned_y
            sp.position = [float(tx), float(ty), float(self.alt_ned)]
        else:
            sp.position = [0.0, 0.0, float(self.alt_ned)]

        sp.velocity = [float('nan'), float('nan'), float('nan')]
        sp.yaw = float(self.sp_yaw_ned)
        sp.timestamp = ts
        self.sp_pub.publish(sp)

        if self.counter >= 20 and self.counter % 20 == 0:
            for sys_id in (self.uav_id + 1, self.uav_id + 2):
                if self.nav_state != 14:
                    self.send_cmd(sys_id, VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                if not self.armed:
                    self.send_cmd(sys_id, VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0, 21196.0)

        if self.counter % 40 == 0:
            self.get_logger().info(
                f"[UAV_{self.uav_id} z={-self.ned_z:.2f}m] Armed:{self.armed} Mode:{self.nav_state}"
            )
        self.counter += 1


def main():
    rclpy.init()
    node = DecentPX4Bridge()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
