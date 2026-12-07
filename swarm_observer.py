#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from matplotlib.colors import ListedColormap
import numpy as np
import math
import time
import json
import matplotlib.pyplot as plt

W_U, W_G, W_C, W_O = -1, 1, 2, 100


class PassiveSwarmObserver(Node):
    def __init__(self):
        super().__init__('swarm_observer')
        self.declare_parameter('num_uavs', 10)
        self.num_uavs = int(self.get_parameter('num_uavs').value)

        self.cov_res = 1.0
        self.fine_res = 0.25
        self.sub = 4
        self.cov_w = self.cov_h = 40
        self.fine_w = self.fine_h = 160
        self.origin_x = self.origin_y = -20.0

        self.phys_obs = np.zeros((self.fine_h, self.fine_w), dtype=bool)
        self.phys_free = np.zeros((self.fine_h, self.fine_w), dtype=bool)
        self.visited = np.zeros((self.cov_h, self.cov_w), dtype=bool)
        self.owner = np.full((self.cov_h, self.cov_w), -1, dtype=np.int8)
        self.uavs = {}
        self.start_time = time.time()

        qos_swarm = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, depth=80)
        self.create_subscription(String, '/swarm/map_delta', self.delta_cb, qos_swarm)
        self.create_subscription(String, '/swarm/intent', self.intent_cb, qos_swarm)

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(9.0, 8.6))
        self.fig.canvas.manager.set_window_title(f'Passive Observer: {self.num_uavs}-UAV Symmetric Decentralized ConCPP')
        self.timer = self.create_timer(1.0, self.render_loop)
        self.get_logger().info("[Passive Observer] Listening to P2P /swarm/map_delta & /swarm/intent (Zero Control)!")

    def delta_cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        pid = int(d['id'])
        for fx, fy in d.get('free', []):
            if 0 <= fx < self.fine_w and 0 <= fy < self.fine_h:
                self.phys_free[fy, fx] = True
        for fx, fy in d.get('obs', []):
            if 0 <= fx < self.fine_w and 0 <= fy < self.fine_h:
                self.phys_obs[fy, fx] = True
        for gx, gy in d.get('cov', []):
            if 0 <= gx < self.cov_w and 0 <= gy < self.cov_h:
                if not self.visited[gy, gx]:
                    self.visited[gy, gx] = True
                    self.owner[gy, gx] = pid

    def intent_cb(self, msg):
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        pid = int(d['id'])
        u = self.uavs.setdefault(pid, {'tx': [], 'ty': []})
        u['cx'] = float(d['cx'])
        u['cy'] = float(d['cy'])
        u['yaw'] = float(d['yaw'])
        u['rev'] = float(d.get('rev_pct', 0.0))
        u['tc'] = float(d.get('tc_ms', 0.0))
        u['ts'] = time.time()
        if not u['tx'] or math.hypot(u['cx'] - u['tx'][-1], u['cy'] - u['ty'][-1]) > 0.15:
            u['tx'].append(u['cx'])
            u['ty'].append(u['cy'])

    def render_loop(self):
        s = self.sub
        f_blk = self.phys_free.reshape(self.cov_h, s, self.cov_w, s)
        o_blk = self.phys_obs.reshape(self.cov_h, s, self.cov_w, s)

        grid = np.full((self.cov_h, self.cov_w), W_U, dtype=np.int8)
        grid[np.sum(f_blk, axis=(1, 3)) >= 2] = W_G
        grid[np.sum(o_blk, axis=(1, 3)) >= 4] = W_O
        grid[self.visited] = W_C

        known_free = np.sum((grid == W_G) | (grid == W_C))
        covered = np.sum(grid == W_C)
        cov_pct = 100.0 * covered / max(1, known_free)

        now = time.time()
        alive = sum(1 for u in self.uavs.values() if (now - u['ts']) < 3.0)

        self.ax.clear()
        # 0=W_U, 1=W_G, 2..11=UAV 0..9, 12=W_O
        vis = np.zeros_like(grid, dtype=int)
        vis[grid == W_U] = 0
        vis[grid == W_G] = 1
        for pid in range(10):
            vis[(grid == W_C) & (self.owner == pid)] = 2 + pid
        vis[grid == W_O] = 12

        cmap = ListedColormap([
            '#e0e0e0', '#fff59d',
            '#bbdefb', '#ffe0b2', '#c8e6c9', '#f8bbd0', '#e1bee7',
            '#b2ebf2', '#d7ccc8', '#fff9c4', '#cfd8dc', '#dcedc8',
            '#b71c1c'
        ])

        extent = [self.origin_x, self.origin_x + self.cov_w * self.cov_res,
                  self.origin_y, self.origin_y + self.cov_h * self.cov_res]
        self.ax.imshow(vis, origin='lower', extent=extent, cmap=cmap, vmin=0, vmax=12)

        oy, ox = np.where(self.phys_obs)
        if len(ox) > 0:
            self.ax.scatter(
                self.origin_x + (ox + 0.5) * self.fine_res,
                self.origin_y + (oy + 0.5) * self.fine_res,
                s=4, c='#4a0000', marker='s', alpha=0.85, label='0.25m Fused Walls'
            )

        colors = [
            'blue', 'darkorange', 'green', 'crimson', 'purple',
            'teal', 'brown', 'olive', 'slategray', 'darkgreen'
        ]
        for pid in sorted(self.uavs.keys()):
            u = self.uavs[pid]
            col = colors[pid % len(colors)]
            active = (now - u['ts']) < 3.0
            lbl = f"UAV_{pid} ({'LIVE' if active else 'OFF'} | Rev:{u['rev']:.0f}%)"
            self.ax.plot(u['tx'], u['ty'], color=col, linewidth=1.4, label=lbl)
            self.ax.plot(u['cx'], u['cy'], 'o' if active else 'x', color=col, markersize=7)
            if active:
                self.ax.arrow(u['cx'], u['cy'], 0.7 * math.cos(u['yaw']), 0.7 * math.sin(u['yaw']),
                              head_width=0.30, head_length=0.30, fc=col, ec=col)

        ky, kx = np.where(grid != W_U)
        if len(kx) > 0:
            self.ax.set_xlim(self.origin_x + int(np.min(kx)) - 2.0, self.origin_x + int(np.max(kx)) + 3.0)
            self.ax.set_ylim(self.origin_y + int(np.min(ky)) - 2.0, self.origin_y + int(np.max(ky)) + 3.0)
        else:
            self.ax.set_xlim(-14.0, 14.0)
            self.ax.set_ylim(-14.0, 14.0)

        elapsed = now - self.start_time
        self.ax.set_title(
            f"{self.num_uavs}-UAV Symmetric Decentralized ConCPP | Cov: {cov_pct:.1f}% | Active UAVs: {alive}/{len(self.uavs)} | t={elapsed:.0f}s"
        )
        self.ax.set_xlabel("World X (m)")
        self.ax.set_ylabel("World Y (m)")
        self.ax.legend(loc='upper right', fontsize='x-small', ncol=2)
        self.ax.grid(True, linestyle='--', alpha=0.4)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def main():
    rclpy.init()
    node = PassiveSwarmObserver()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
