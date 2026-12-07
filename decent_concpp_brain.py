#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseStamped, TransformStamped
from std_msgs.msg import String
from px4_msgs.msg import VehicleOdometry
from tf2_ros import TransformBroadcaster
from collections import deque
import numpy as np
import math
import time
import heapq
import json
import csv
import os

# ConCPP 4-Set Workspace States
W_U = -1    # Unexplored
W_G = 1     # Explored obstacle-free, unvisited goal
W_C = 2     # Explored obstacle-free, covered
W_O = 100   # Obstacle


class DecentralizedConCPPBrain(Node):
    def __init__(self):
        super().__init__('decent_concpp_brain')

        # 100% Symmetric per-UAV parameters
        self.declare_parameter('uav_id', 0)
        self.declare_parameter('num_uavs', 10)
        self.declare_parameter('px4_ns', '/uav_1')
        self.declare_parameter('spawn_x', -4.5)
        self.declare_parameter('spawn_y', -2.5)
        self.declare_parameter('gossip_k', 6)

        self.uav_id = int(self.get_parameter('uav_id').value)
        self.num_uavs = max(1, int(self.get_parameter('num_uavs').value))
        self.px4_ns = str(self.get_parameter('px4_ns').value)
        self.ros_ns = f'/uav{self.uav_id}'
        self.spawn_x = float(self.get_parameter('spawn_x').value)
        self.spawn_y = float(self.get_parameter('spawn_y').value)
        self.gossip_k = max(1, int(self.get_parameter('gossip_k').value))

        # General N-drone radial dispersion vector
        theta = (2.0 * math.pi * self.uav_id) / self.num_uavs + math.pi
        self.disp_ux = math.cos(theta)
        self.disp_uy = math.sin(theta)

        # Environment-Agnostic 40m x 40m Local Workspace
        self.cov_res = 1.0
        self.fine_res = 0.25
        self.sub = 4
        self.cov_w = 40
        self.cov_h = 40
        self.fine_w = self.cov_w * self.sub
        self.fine_h = self.cov_h * self.sub
        self.origin_x = -20.0
        self.origin_y = -20.0

        # Prop-safe circular C-space disks (0.56m normal, 0.50m doorway escape)
        self.disk_offsets = [
            (dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)
            if 0 < (dx * dx + dy * dy) <= 5
        ]
        self.tight_offsets = [
            (dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)
            if 0 < (dx * dx + dy * dy) <= 4
        ]

        # Layer A: Fine 0.25m Physical Map & Dual C-Space
        self.phys_log_odds = np.zeros((self.fine_h, self.fine_w), dtype=np.float32)
        self.phys_obs = np.zeros((self.fine_h, self.fine_w), dtype=bool)
        self.c_obs = np.zeros((self.fine_h, self.fine_w), dtype=bool)
        self.c_obs_tight = np.zeros((self.fine_h, self.fine_w), dtype=bool)

        # Layer B: 1.0m ConCPP Coverage Grid + Ownership & Unreachable Tracker
        self.grid = np.full((self.cov_h, self.cov_w), W_U, dtype=np.int8)
        self.visited = np.zeros((self.cov_h, self.cov_w), dtype=bool)
        self.unreachable_wg = np.zeros((self.cov_h, self.cov_w), dtype=bool)
        self.owner = np.full((self.cov_h, self.cov_w), -1, dtype=np.int8)

        # Decentralized P2P Sync Buffers
        self.dirty_obs = set()
        self.dirty_free = set()
        self.dirty_cov = set()
        self.peers = {}
        self.synced_peers = set()

        # Pose State in Common World ENU
        self.cx, self.cy, self.cz = self.spawn_x, self.spawn_y, 0.0
        self.roll = self.pitch = self.yaw = 0.0
        self.odom_ready = False

        # Perception & Safety State
        self.cam_frames = 0
        self.cam_optical_frame = None
        self.front_min_dist = 9.9
        self.last_pc_t = 0.0

        # Startup 360-degree Local-Map Bootstrap Scan
        self.bootstrap_headings = [0.0, math.pi / 2.0, math.pi, -math.pi / 2.0]
        self.bootstrap_idx = 0
        self.bootstrap_dwell_start = None
        self.bootstrap_done = False

        # Path Execution State
        self.current_path = []
        self.using_tight_escape = False
        self.wp_idx = 0
        self.goal_cell = None
        self.turn_settle_until = 0.0
        self.mission_done = False
        self.blocked_edges = {}
        self.shield_streak = 0
        self.unreach_strikes = 0
        self.last_hold_log = 0.0
        self.progress_pos = (self.cx, self.cy)
        self.progress_time = time.time()

        # Telemetry & Empirical Metrics
        self.revisits = 0
        self.unique_visited = 0
        self.last_cell = None
        self.plan_calls = 0
        self.last_tc_ms = 0.0
        self.shield_triggers = 0
        self.peer_yields = 0
        self.start_time = time.time()
        self.csv_path = os.path.expanduser(f'~/decent{self.num_uavs}_uav{self.uav_id}_metrics.csv')
        with open(self.csv_path, 'w', newline='') as f:
            csv.writer(f).writerow([
                'Elapsed_s', 'Team_Cov_Pct', 'Own_Cov_Cells', 'W_G_Count', 'W_O_Count',
                'Revisits', 'Revisit_Ratio_Pct', 'Plan_Calls', 'Tc_ms', 'Shield_Triggers', 'Peer_Yields'
            ])

        self.tf_broadcaster = TransformBroadcaster(self)

        qos_px4 = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        qos_sensor = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=5)
        qos_swarm = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=40)

        self.create_subscription(VehicleOdometry, f'{self.px4_ns}/fmu/out/vehicle_odometry', self.odom_cb, qos_px4)
        self.create_subscription(PointCloud2, f'{self.ros_ns}/depth_camera/points', self.pc_cb, qos_sensor)
        self.target_pub = self.create_publisher(PoseStamped, f'{self.ros_ns}/target_pose', 10)

        # Decentralized P2P Swarm Topics
        self.delta_pub = self.create_publisher(String, '/swarm/map_delta', qos_swarm)
        self.intent_pub = self.create_publisher(String, '/swarm/intent', qos_swarm)
        self.create_subscription(String, '/swarm/map_delta', self.peer_delta_cb, qos_swarm)
        self.create_subscription(String, '/swarm/intent', self.peer_intent_cb, qos_swarm)

        self.control_timer = self.create_timer(0.1, self.control_loop)     # 10 Hz
        self.intent_timer = self.create_timer(0.2, self.broadcast_intent)  # 5 Hz
        self.delta_timer = self.create_timer(0.5, self.broadcast_delta)    # 2 Hz
        self.step_count = 0
        self.get_logger().info(
            f"[Symmetric UAV_{self.uav_id}/{self.num_uavs}] Active! Spawn=({self.spawn_x}, {self.spawn_y}) gossip_k={self.gossip_k}"
        )

    # ---------------- Coordinate Helpers ----------------
    def world_to_fine(self, wx, wy):
        fx = int((wx - self.origin_x) / self.fine_res)
        fy = int((wy - self.origin_y) / self.fine_res)
        return max(0, min(self.fine_w - 1, fx)), max(0, min(self.fine_h - 1, fy))

    def world_to_cov(self, wx, wy):
        gx = int((wx - self.origin_x) / self.cov_res)
        gy = int((wy - self.origin_y) / self.cov_res)
        return max(0, min(self.cov_w - 1, gx)), max(0, min(self.cov_h - 1, gy))

    def get_safe_cell_target(self, gx, gy):
        s = self.sub
        for mask in (self.c_obs, self.c_obs_tight):
            sub_m = mask[gy * s:(gy + 1) * s, gx * s:(gx + 1) * s]
            fy_idx, fx_idx = np.where(~sub_m)
            if len(fx_idx) > 0:
                wx = self.origin_x + (gx * s + float(np.mean(fx_idx)) + 0.5) * self.fine_res
                wy = self.origin_y + (gy * s + float(np.mean(fy_idx)) + 0.5) * self.fine_res
                return wx, wy
        return self.origin_x + (gx + 0.5) * self.cov_res, self.origin_y + (gy + 0.5) * self.cov_res

    def send_target_world(self, wx, wy, yaw_enu):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = float(wx - self.spawn_x)
        msg.pose.position.y = float(wy - self.spawn_y)
        msg.pose.position.z = 2.5
        msg.pose.orientation.z = float(yaw_enu)
        self.target_pub.publish(msg)

    # ---------------- Decentralized P2P Swarm Sync ----------------
    def nearest_peer_ids(self):
        act = self.active_peers()
        ranked = sorted(act.items(), key=lambda kv: math.hypot(kv[1]['cx'] - self.cx, kv[1]['cy'] - self.cy))
        return [pid for pid, _ in ranked[:self.gossip_k]]

    def queue_full_map_sync(self):
        oy, ox = np.where(self.phys_obs)
        for fx, fy in zip(ox[-200:].tolist(), oy[-200:].tolist()):
            self.dirty_obs.add((fx, fy))
        cy, cx = np.where(self.visited)
        for gx, gy in zip(cx[-150:].tolist(), cy[-150:].tolist()):
            self.dirty_cov.add((gx, gy))

    def broadcast_intent(self):
        if not self.odom_ready or self.cz < 1.8 or abs(self.roll) > 0.6 or abs(self.pitch) > 0.6:
            return
        cov_pct, own_cov, wg_cnt, wo_cnt, rev_ratio = self.compute_metrics()
        rem = [list(c) for c in self.current_path[self.wp_idx:self.wp_idx + 6]]
        payload = {
            'id': self.uav_id,
            'cx': round(self.cx, 3),
            'cy': round(self.cy, 3),
            'yaw': round(self.yaw, 3),
            'goal': list(self.goal_cell) if self.goal_cell else None,
            'path': rem,
            'rev_pct': round(rev_ratio, 1),
            'tc_ms': round(self.last_tc_ms, 2),
            'done': self.mission_done
        }
        m = String()
        m.data = json.dumps(payload, separators=(',', ':'))
        self.intent_pub.publish(m)

    def broadcast_delta(self):
        if not self.dirty_obs and not self.dirty_free and not self.dirty_cov:
            return
        targets = self.nearest_peer_ids() if self.num_uavs > 6 else None
        payload = {
            'id': self.uav_id,
            'targets': targets,
            'obs': [list(c) for c in list(self.dirty_obs)[:180]],
            'free': [list(c) for c in list(self.dirty_free)[:220]],
            'cov': [list(c) for c in list(self.dirty_cov)[:150]],
        }
        self.dirty_obs.clear()
        self.dirty_free.clear()
        self.dirty_cov.clear()
        m = String()
        m.data = json.dumps(payload, separators=(',', ':'))
        self.delta_pub.publish(m)

    def peer_intent_cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        pid = int(d['id'])
        if pid == self.uav_id:
            return
        if pid not in self.synced_peers:
            self.synced_peers.add(pid)
            self.queue_full_map_sync()
        p = self.peers.setdefault(pid, {})
        p['cx'] = float(d['cx'])
        p['cy'] = float(d['cy'])
        p['yaw'] = float(d['yaw'])
        p['goal'] = tuple(d['goal']) if d['goal'] else None
        p['path'] = [tuple(c) for c in d.get('path', [])]
        p['ts'] = time.time()

    def peer_delta_cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        pid = int(d['id'])
        if pid == self.uav_id:
            return
        targets = d.get('targets', None)
        is_fine_target = (targets is None or self.uav_id in targets)

        changed = False
        if is_fine_target:
            for fx, fy in d.get('free', []):
                if 0 <= fx < self.fine_w and 0 <= fy < self.fine_h:
                    if self.phys_log_odds[fy, fx] < 1.2:
                        self.phys_log_odds[fy, fx] = min(self.phys_log_odds[fy, fx], -1.2)
                        changed = True
            for fx, fy in d.get('obs', []):
                if 0 <= fx < self.fine_w and 0 <= fy < self.fine_h:
                    self.phys_log_odds[fy, fx] = max(self.phys_log_odds[fy, fx], 2.4)
                    changed = True

        for gx, gy in d.get('cov', []):
            if 0 <= gx < self.cov_w and 0 <= gy < self.cov_h:
                if not self.visited[gy, gx]:
                    self.visited[gy, gx] = True
                    self.owner[gy, gx] = pid
                    changed = True
        if changed:
            self.rebuild_cspace_and_cov_grid()

    def active_peers(self):
        now = time.time()
        return {pid: p for pid, p in self.peers.items() if (now - p.get('ts', 0.0)) < 3.0}

    # ---------------- Mapping & C-Space ----------------
    def dilate_mask(self, p, offsets):
        c = p.copy()
        h, w = p.shape
        for dx, dy in offsets:
            src_y = slice(max(0, -dy), min(h, h - dy))
            dst_y = slice(max(0, dy), min(h, h + dy))
            src_x = slice(max(0, -dx), min(w, w - dx))
            dst_x = slice(max(0, dx), min(w, w + dx))
            c[dst_y, dst_x] |= p[src_y, src_x]
        return c

    def rebuild_cspace_and_cov_grid(self):
        raw_p = (self.phys_log_odds >= 1.8)
        nbrs = np.zeros_like(raw_p, dtype=np.int8)
        nbrs[1:, :] += raw_p[:-1, :]; nbrs[:-1, :] += raw_p[1:, :]
        nbrs[:, 1:] += raw_p[:, :-1]; nbrs[:, :-1] += raw_p[:, 1:]
        nbrs[1:, 1:] += raw_p[:-1, :-1]; nbrs[1:, :-1] += raw_p[:-1, 1:]
        nbrs[:-1, 1:] += raw_p[1:, :-1]; nbrs[:-1, :-1] += raw_p[1:, 1:]
        p = raw_p & (nbrs >= 2)
        self.phys_obs = p

        self.c_obs = self.dilate_mask(p, self.disk_offsets)
        self.c_obs_tight = self.dilate_mask(p, self.tight_offsets)

        s = self.sub
        c_blocks = self.c_obs.reshape(self.cov_h, s, self.cov_w, s)
        free_fine = (self.phys_log_odds <= -0.35) & (~self.c_obs)
        f_blocks = free_fine.reshape(self.cov_h, s, self.cov_w, s)
        p_blocks = p.reshape(self.cov_h, s, self.cov_w, s)

        safe_free_cnt = np.sum(f_blocks, axis=(1, 3))
        safe_any_cnt = np.sum(~c_blocks, axis=(1, 3))
        has_phys_obs = np.any(p_blocks, axis=(1, 3))

        new_grid = np.full((self.cov_h, self.cov_w), W_U, dtype=np.int8)
        new_grid[safe_free_cnt >= 2] = W_G
        new_grid[(safe_any_cnt < 2) | (has_phys_obs & (safe_free_cnt < 2)) | self.unreachable_wg] = W_O
        new_grid[self.visited] = W_C
        self.grid = new_grid

    def edge_clear_in_cspace(self, c1, c2, use_tight=False):
        mask = self.c_obs_tight if use_tight else self.c_obs
        s = self.sub
        x1, y1 = c1
        x2, y2 = c2
        dx, dy = x2 - x1, y2 - y1
        if dx == 1:
            return bool(np.any((~mask[y1*s:(y1+1)*s, x1*s + s - 1]) & (~mask[y1*s:(y1+1)*s, x2*s])))
        if dx == -1:
            return bool(np.any((~mask[y1*s:(y1+1)*s, x1*s]) & (~mask[y1*s:(y1+1)*s, x2*s + s - 1])))
        if dy == 1:
            return bool(np.any((~mask[y1*s + s - 1, x1*s:(x1+1)*s]) & (~mask[y2*s, x1*s:(x1+1)*s])))
        if dy == -1:
            return bool(np.any((~mask[y1*s, x1*s:(x1+1)*s]) & (~mask[y2*s + s - 1, x1*s:(x1+1)*s])))
        return False

    def prune_unreachable_wg(self):
        """Convert C-space-disconnected W_G wall/corner pockets to W_O so drones never hang on unreachable cells."""
        sx, sy = self.world_to_cov(self.cx, self.cy)
        reachable = {(sx, sy)}
        q = deque([(sx, sy)])
        dirs = ((0, 1), (0, -1), (-1, 0), (1, 0))
        while q:
            cx_g, cy_g = q.popleft()
            for dx, dy in dirs:
                nx, ny = cx_g + dx, cy_g + dy
                if (nx, ny) not in reachable and 1 <= nx < self.cov_w - 1 and 1 <= ny < self.cov_h - 1:
                    if self.grid[ny, nx] in (W_G, W_C) and self.edge_clear_in_cspace((cx_g, cy_g), (nx, ny), use_tight=True):
                        reachable.add((nx, ny))
                        q.append((nx, ny))

        wg_y, wg_x = np.where(self.grid == W_G)
        pruned = 0
        for gx, gy in zip(wg_x.tolist(), wg_y.tolist()):
            if (gx, gy) not in reachable:
                self.unreachable_wg[gy, gx] = True
                pruned += 1
        if pruned > 0:
            self.rebuild_cspace_and_cov_grid()
            self.get_logger().info(f"[UAV_{self.uav_id}] Pruned {pruned} unreachable corner W_G cells.")
        return pruned

    # ---------------- Sensor Callbacks ----------------
    def odom_cb(self, msg):
        x = float(msg.position[1]) + self.spawn_x
        y = float(msg.position[0]) + self.spawn_y
        z = float(-msg.position[2])

        q0, q1, q2, q3 = float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        self.roll = math.atan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
        self.pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q0 * q2 - q3 * q1))))
        yaw_ned = math.atan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
        self.yaw = math.atan2(math.sin(math.pi / 2.0 - yaw_ned), math.cos(math.pi / 2.0 - yaw_ned))

        self.cx, self.cy, self.cz = x, y, z
        self.odom_ready = True

        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'odom'
        t.child_frame_id = f'uav{self.uav_id}_base_link'
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = x, y, z
        t.transform.rotation.w = math.cos(self.yaw * 0.5)
        t.transform.rotation.z = math.sin(self.yaw * 0.5)
        self.tf_broadcaster.sendTransform(t)

        if z > 1.8:
            fx, fy = self.world_to_fine(x, y)
            self.phys_log_odds[max(0, fy-1):min(self.fine_h, fy+2), max(0, fx-1):min(self.fine_w, fx+2)] = -2.5

            cgx, cgy = self.world_to_cov(x, y)
            tx, ty = self.get_safe_cell_target(cgx, cgy)
            if math.hypot(x - tx, y - ty) < 0.45:
                if self.last_cell != (cgx, cgy):
                    if self.visited[cgy, cgx]:
                        self.revisits += 1
                    else:
                        self.unique_visited += 1
                    self.last_cell = (cgx, cgy)
                if not self.visited[cgy, cgx]:
                    self.visited[cgy, cgx] = True
                    self.owner[cgy, cgx] = self.uav_id
                    self.dirty_cov.add((cgx, cgy))

    def pc_cb(self, msg):
        now = time.time()
        if (now - self.last_pc_t) < 0.08:
            return
        self.last_pc_t = now
        self.cam_frames += 1
        if not self.odom_ready or self.cz < 1.8:
            return
        if abs(self.roll) > 0.22 or abs(self.pitch) > 0.22:
            return

        raw = np.frombuffer(msg.data, dtype=np.float32)
        floats_per_pt = msg.point_step // 4
        if floats_per_pt < 3:
            return
        pts = raw.reshape(-1, floats_per_pt)[::8, :3]
        valid = np.isfinite(pts).all(axis=1) & (np.abs(pts[:, 0]) < 15.0) & (np.abs(pts[:, 1]) < 15.0) & (np.abs(pts[:, 2]) < 15.0)
        pts = pts[valid]
        if len(pts) == 0:
            self.front_min_dist = 9.9
            return

        if self.cam_optical_frame is None and len(pts) > 50:
            pos_x = np.count_nonzero((pts[:, 0] > 0.3) & (pts[:, 0] < 8.0))
            pos_z = np.count_nonzero((pts[:, 2] > 0.3) & (pts[:, 2] < 8.0))
            self.cam_optical_frame = (pos_z > pos_x * 1.3)
            mode_str = "Optical (+Z fwd)" if self.cam_optical_frame else "Body (+X fwd)"
            self.get_logger().info(f"[UAV_{self.uav_id} Perception] Locked Depth Frame: {mode_str}")

        if self.cam_optical_frame:
            fwd, left, up = pts[:, 2], -pts[:, 0], -pts[:, 1]
        else:
            fwd, left, up = pts[:, 0], pts[:, 1], pts[:, 2]

        rel_z = up - fwd * math.sin(self.pitch)
        wall_mask = (fwd > 0.25) & (fwd < 5.0) & (rel_z > -0.30) & (rel_z < 0.45)
        fwd_w, left_w = fwd[wall_mask], left[wall_mask]

        corridor_mask = (np.abs(left_w) < 0.50) & (fwd_w > 0.25)
        if np.count_nonzero(corridor_mask) >= 6:
            self.front_min_dist = float(np.percentile(fwd_w[corridor_mask], 12))
        else:
            self.front_min_dist = 9.9

        peers = self.active_peers()
        angles_w = np.arctan2(left_w, fwd_w) if len(fwd_w) > 0 else np.array([])
        for ang_off in np.linspace(-0.52, 0.52, 25):
            if len(fwd_w) > 0:
                sec = np.abs(angles_w - ang_off) < 0.025
                sec_pts = fwd_w[sec]
                if len(sec_pts) >= 6:
                    min_r, hit = float(np.percentile(sec_pts, 18)), True
                else:
                    min_r, hit = 4.0, False
            else:
                min_r, hit = 4.0, False

            ray_ang = self.yaw + ang_off
            ca, sa = math.cos(ray_ang), math.sin(ray_ang)

            free_limit = min(3.6, min_r - 0.15)
            for d in np.arange(0.30, max(0.30, free_limit), 0.18):
                fx, fy = self.world_to_fine(self.cx + d * ca, self.cy + d * sa)
                prev = self.phys_log_odds[fy, fx]
                new_val = max(-2.5, prev - 0.40)
                self.phys_log_odds[fy, fx] = new_val
                if prev > -1.0 and new_val <= -1.0:
                    self.dirty_free.add((fx, fy))

            if hit and min_r < 3.4:
                hx = self.cx + (min_r + 0.06) * ca
                hy = self.cy + (min_r + 0.06) * sa
                is_peer = any(math.hypot(hx - p['cx'], hy - p['cy']) < 0.70 for p in peers.values())
                if not is_peer:
                    fx, fy = self.world_to_fine(hx, hy)
                    prev = self.phys_log_odds[fy, fx]
                    new_val = min(3.5, prev + 0.85)
                    self.phys_log_odds[fy, fx] = new_val
                    if prev < 1.8 and new_val >= 1.8:
                        self.dirty_obs.add((fx, fy))

        self.rebuild_cspace_and_cov_grid()

    # ---------------- Decentralized ConCPP Planner ----------------
    def near_obstacle_coarse(self, gx, gy):
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                nx, ny = gx + ox, gy + oy
                if 0 <= nx < self.cov_w and 0 <= ny < self.cov_h:
                    if self.grid[ny, nx] == W_O:
                        return True
        return False

    def wg_degree(self, gx, gy):
        cnt = 0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = gx + dx, gy + dy
            if 0 <= nx < self.cov_w and 0 <= ny < self.cov_h:
                if self.grid[ny, nx] == W_G:
                    cnt += 1
        return cnt

    def peer_reserved_cells(self):
        res = set()
        for p in self.active_peers().values():
            px, py = self.world_to_cov(p['cx'], p['cy'])
            res.add((px, py))
            for c in p.get('path', [])[:1]:
                res.add(c)
        return res

    def peer_goal_penalty(self, gx, gy):
        pen = 0.0
        wx = self.origin_x + (gx + 0.5) * self.cov_res
        wy = self.origin_y + (gy + 0.5) * self.cov_res
        peers = self.active_peers()
        for p in peers.values():
            if p.get('goal') == (gx, gy):
                pen += 25.0
            elif (gx, gy) in p.get('path', []):
                pen += 14.0
            elif p.get('goal') is not None:
                gpx = self.origin_x + (p['goal'][0] + 0.5) * self.cov_res
                gpy = self.origin_y + (p['goal'][1] + 0.5) * self.cov_res
                dg = math.hypot(wx - gpx, wy - gpy)
                if dg < 6.0:
                    pen += 2.5 * (6.0 - dg)
            dp = math.hypot(wx - p['cx'], wy - p['cy'])
            if dp < 5.0:
                pen += 1.8 * (5.0 - dp)
        if peers:
            proj = (wx - self.spawn_x) * self.disp_ux + (wy - self.spawn_y) * self.disp_uy
            sector_w = 0.35 if len(peers) >= 3 else 0.18
            pen += -sector_w * proj
        return pen

    def cop_for_par(self, use_tight=False):
        now_t = time.time()
        self.blocked_edges = {k: exp for k, exp in self.blocked_edges.items() if exp > now_t}

        sx, sy = self.world_to_cov(self.cx, self.cy)
        dirs = [(0, 1), (0, -1), (-1, 0), (1, 0)]
        peer_res = self.peer_reserved_cells()

        if not use_tight:
            best_dir = None
            best_adj_score = float('inf')
            for dx, dy in dirs:
                nx, ny = sx + dx, sy + dy
                if 1 <= nx < self.cov_w - 1 and 1 <= ny < self.cov_h - 1:
                    if (self.grid[ny, nx] == W_G
                            and (nx, ny) not in peer_res
                            and ((sx, sy), (nx, ny)) not in self.blocked_edges
                            and self.edge_clear_in_cspace((sx, sy), (nx, ny), use_tight=False)):
                        step_yaw = math.atan2(dy, dx)
                        yaw_diff = abs(math.atan2(math.sin(step_yaw - self.yaw), math.cos(step_yaw - self.yaw)))
                        ns_bonus = 0.0 if dx == 0 else 0.35
                        deg_pen = 0.18 * self.wg_degree(nx, ny)
                        score = 0.40 * yaw_diff + ns_bonus + deg_pen + self.peer_goal_penalty(nx, ny)
                        if score < best_adj_score:
                            best_adj_score = score
                            best_dir = (dx, dy)

            if best_dir is not None:
                dx, dy = best_dir
                lane = []
                cx_l, cy_l = sx, sy
                while True:
                    nx, ny = cx_l + dx, cy_l + dy
                    if (1 <= nx < self.cov_w - 1 and 1 <= ny < self.cov_h - 1
                            and self.grid[ny, nx] == W_G
                            and (nx, ny) not in peer_res
                            and ((cx_l, cy_l), (nx, ny)) not in self.blocked_edges
                            and self.edge_clear_in_cspace((cx_l, cy_l), (nx, ny), use_tight=False)):
                        lane.append((nx, ny))
                        cx_l, cy_l = nx, ny
                    else:
                        break
                return lane[-1], lane

        pq = [(0.0, (sx, sy), self.yaw)]
        came_from = {}
        g_score = {(sx, sy): 0.0}

        best_goal = None
        best_score = float('inf')

        while pq:
            cost, cur, cur_yaw = heapq.heappop(pq)
            if cost > best_score + 0.8:
                break
            cx_g, cy_g = cur

            if cur != (sx, sy) and self.grid[cy_g, cx_g] == W_G:
                score = cost + 0.15 * self.wg_degree(cx_g, cy_g) + self.peer_goal_penalty(cx_g, cy_g)
                if score < best_score:
                    best_score = score
                    best_goal = cur
                continue

            for dx, dy in dirs:
                nx, ny = cx_g + dx, cy_g + dy
                if 1 <= nx < self.cov_w - 1 and 1 <= ny < self.cov_h - 1:
                    st = self.grid[ny, nx]
                    if st not in (W_G, W_C):
                        continue
                    if ((cx_g, cy_g), (nx, ny)) in self.blocked_edges:
                        continue
                    if not self.edge_clear_in_cspace((cx_g, cy_g), (nx, ny), use_tight=use_tight):
                        continue
                    revisit_step_pen = 1.2 if st == W_C else 0.0
                    peer_step_pen = 4.0 if (nx, ny) in peer_res else 0.0
                    step_yaw = math.atan2(dy, dx)
                    yaw_diff = abs(math.atan2(math.sin(step_yaw - cur_yaw), math.cos(step_yaw - cur_yaw)))
                    new_cost = cost + 1.0 + revisit_step_pen + peer_step_pen + 0.10 * yaw_diff
                    if new_cost < g_score.get((nx, ny), float('inf')):
                        g_score[(nx, ny)] = new_cost
                        came_from[(nx, ny)] = cur
                        heapq.heappush(pq, (new_cost, (nx, ny), step_yaw))

        if best_goal is None:
            return None, []

        path = []
        cur = best_goal
        while cur in came_from:
            path.append(cur)
            cur = came_from[cur]
        path.reverse()
        return best_goal, path

    def plan_next_goal_with_fallback(self):
        t0 = time.perf_counter()
        self.plan_calls += 1
        goal, path = self.cop_for_par(use_tight=False)
        if goal is not None:
            self.using_tight_escape = False
            self.last_tc_ms = (time.perf_counter() - t0) * 1000.0
            return goal, path

        if self.blocked_edges:
            self.blocked_edges.clear()
            goal, path = self.cop_for_par(use_tight=False)
            if goal is not None:
                self.using_tight_escape = False
                self.last_tc_ms = (time.perf_counter() - t0) * 1000.0
                return goal, path

        goal, path = self.cop_for_par(use_tight=True)
        self.last_tc_ms = (time.perf_counter() - t0) * 1000.0
        if goal is not None:
            self.using_tight_escape = True
            return goal, path

        return None, []

    def is_straight_ahead(self):
        if self.wp_idx + 1 >= len(self.current_path):
            return False
        cur_c = self.world_to_cov(self.cx, self.cy)
        w0 = self.current_path[self.wp_idx]
        w1 = self.current_path[self.wp_idx + 1]
        return (w0[0] - cur_c[0], w0[1] - cur_c[1]) == (w1[0] - w0[0], w1[1] - w0[1])

    # ---------------- 10 Hz Autonomous Control Loop ----------------
    def control_loop(self):
        if not self.odom_ready or self.cz < 2.0:
            return

        has_wg = bool(np.any(self.grid == W_G))
        if self.mission_done:
            if has_wg:
                self.mission_done = False
                self.goal_cell = None
            else:
                self.send_target_world(self.cx, self.cy, self.yaw)
                return

        self.step_count += 1
        if self.step_count == 30 and self.cam_frames == 0:
            self.get_logger().warn(f"WARNING: UAV_{self.uav_id} received 0 depth frames!")

        if not self.bootstrap_done:
            target_yaw = self.bootstrap_headings[self.bootstrap_idx]
            yaw_err = abs(math.atan2(math.sin(target_yaw - self.yaw), math.cos(target_yaw - self.yaw)))
            self.send_target_world(self.cx, self.cy, target_yaw)
            if yaw_err < 0.20:
                if self.bootstrap_dwell_start is None:
                    self.bootstrap_dwell_start = time.time()
                elif time.time() - self.bootstrap_dwell_start >= 0.35:
                    self.bootstrap_idx += 1
                    self.bootstrap_dwell_start = None
                    if self.bootstrap_idx >= len(self.bootstrap_headings):
                        self.bootstrap_done = True
                        self.progress_pos = (self.cx, self.cy)
                        self.progress_time = time.time()
                        self.get_logger().info(f"[UAV_{self.uav_id}] 360° Bootstrap Complete! Starting P2P sweep...")
            return

        if self.cam_frames == 0:
            self.send_target_world(self.cx, self.cy, self.yaw)
            return

        if math.hypot(self.cx - self.progress_pos[0], self.cy - self.progress_pos[1]) > 0.18:
            self.progress_pos = (self.cx, self.cy)
            self.progress_time = time.time()

        # C-Space-Checked Same-Altitude Inter-Drone Collision Guard (Zero Wall-Push Guarantee)
        peers = self.active_peers()
        nearest_p = None
        min_pd = 99.0
        for pid, p in peers.items():
            d_peer = math.hypot(self.cx - p['cx'], self.cy - p['cy'])
            if d_peer < min_pd:
                min_pd = d_peer
                nearest_p = (pid, p)

        if nearest_p is not None and min_pd < 1.15:
            pid, p = nearest_p
            if self.uav_id > pid or min_pd < 0.85:
                self.peer_yields += 1
                ang_away = math.atan2(self.cy - p['cy'], self.cx - p['cx'])
                esc_x = self.cx + 0.45 * math.cos(ang_away)
                esc_y = self.cy + 0.45 * math.sin(ang_away)
                fx_e, fy_e = self.world_to_fine(esc_x, esc_y)
                # Only sidestep if escape point is verified C-space free & away from front wall; otherwise hover-brake
                if not self.c_obs[fy_e, fx_e] and self.front_min_dist > 0.95:
                    self.send_target_world(esc_x, esc_y, self.yaw)
                else:
                    self.send_target_world(self.cx, self.cy, self.yaw)
                return

        path_invalid = False
        cur_cell = self.world_to_cov(self.cx, self.cy)
        if self.goal_cell and self.grid[self.goal_cell[1], self.goal_cell[0]] == W_C:
            path_invalid = True

        prev_c = cur_cell
        for gx, gy in self.current_path[self.wp_idx:]:
            if self.grid[gy, gx] == W_O or not self.edge_clear_in_cspace(prev_c, (gx, gy), use_tight=self.using_tight_escape):
                path_invalid = True
                break
            prev_c = (gx, gy)

        hard_stop = (self.front_min_dist < 0.72)
        if self.current_path and self.wp_idx < len(self.current_path):
            nx, ny = self.current_path[self.wp_idx]
            wx_n, wy_n = self.get_safe_cell_target(nx, ny)
            dist_n = math.hypot(wx_n - self.cx, wy_n - self.cy)
            desired_yaw = math.atan2(wy_n - self.cy, wx_n - self.cx)
            facing_target = abs(math.atan2(math.sin(desired_yaw - self.yaw), math.cos(desired_yaw - self.yaw))) < 0.28

            if facing_target and (self.front_min_dist < min(0.82, dist_n + 0.15) or hard_stop):
                self.shield_streak += 1
                self.shield_triggers += 1
                self.send_target_world(self.cx, self.cy, self.yaw)
                if self.shield_streak >= 3:
                    self.blocked_edges[(cur_cell, (nx, ny))] = time.time() + 6.0
                    self.shield_streak = 0
                    path_invalid = True
            else:
                self.shield_streak = 0

            if (time.time() - self.progress_time) > 3.0:
                self.blocked_edges[(cur_cell, (nx, ny))] = time.time() + 6.0
                self.progress_time = time.time()
                path_invalid = True

        if self.goal_cell is None or path_invalid or self.wp_idx >= len(self.current_path):
            goal, path = self.plan_next_goal_with_fallback()
            if goal is None:
                self.goal_cell = None
                self.current_path = []
                self.send_target_world(self.cx, self.cy, self.yaw)
                self.unreach_strikes += 1
                if self.unreach_strikes >= 5 and has_wg:
                    self.prune_unreachable_wg()
                    self.unreach_strikes = 0
                    has_wg = bool(np.any(self.grid == W_G))
                if not has_wg:
                    self.mission_done = True
                    self.get_logger().info(f"[UAV_{self.uav_id}] W_G empty -> 100% Swarm Coverage Complete!")
                elif time.time() - self.last_hold_log > 4.0:
                    self.last_hold_log = time.time()
                    self.get_logger().info(f"[UAV_{self.uav_id}] W_G={int(np.sum(self.grid == W_G))} blocked; checking reachability...")
                return
            self.unreach_strikes = 0
            self.goal_cell = goal
            self.current_path = path
            self.wp_idx = 0

        gx, gy = self.current_path[self.wp_idx]
        wx, wy = self.get_safe_cell_target(gx, gy)
        dist = math.hypot(wx - self.cx, wy - self.cy)
        fast_ok = self.is_straight_ahead() and not self.near_obstacle_coarse(gx, gy) and not self.using_tight_escape
        arrival_thresh = 0.45 if fast_ok else 0.22

        if dist < arrival_thresh:
            self.wp_idx += 1
            if self.wp_idx >= len(self.current_path):
                self.goal_cell = None
                return
            gx, gy = self.current_path[self.wp_idx]
            wx, wy = self.get_safe_cell_target(gx, gy)

        desired_yaw = math.atan2(wy - self.cy, wx - self.cx)
        yaw_err = abs(math.atan2(math.sin(desired_yaw - self.yaw), math.cos(desired_yaw - self.yaw)))

        if yaw_err > 0.24:
            self.turn_settle_until = time.time() + 0.15
            self.send_target_world(self.cx, self.cy, desired_yaw)
        elif time.time() < self.turn_settle_until or hard_stop:
            self.send_target_world(self.cx, self.cy, desired_yaw)
        else:
            self.send_target_world(wx, wy, desired_yaw)

        if self.step_count % 5 == 0:
            self.log_csv()

    def compute_metrics(self):
        known_free = np.sum((self.grid == W_G) | (self.grid == W_C))
        covered = np.sum(self.grid == W_C)
        own_cov = int(np.sum(self.owner == self.uav_id))
        cov_pct = 100.0 * covered / max(1, known_free)
        rev_ratio = 100.0 * self.revisits / max(1, self.unique_visited + self.revisits)
        return cov_pct, own_cov, int(np.sum(self.grid == W_G)), int(np.sum(self.grid == W_O)), rev_ratio

    def log_csv(self):
        cov_pct, own_cov, wg_cnt, wo_cnt, rev_ratio = self.compute_metrics()
        with open(self.csv_path, 'a', newline='') as f:
            csv.writer(f).writerow([
                f"{time.time() - self.start_time:.1f}", f"{cov_pct:.2f}", own_cov,
                wg_cnt, wo_cnt, self.revisits, f"{rev_ratio:.1f}",
                self.plan_calls, f"{self.last_tc_ms:.2f}", self.shield_triggers, self.peer_yields
            ])


def main():
    rclpy.init()
    node = DecentralizedConCPPBrain()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
