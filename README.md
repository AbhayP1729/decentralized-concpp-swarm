# Symmetric Decentralized Online Concurrent Multi-Robot Coverage Path Planning (ConCPP)

A **100% symmetric, zero-SPOF decentralized multi-UAV coverage planning framework** built on **ROS 2 Humble**, **Gazebo Harmonic**, **PX4 SITL**, and **QGroundControl**. Every quadcopter runs an identical, memory-isolated onboard planner (`decent_concpp_brain.py`) and coordinates asynchronously over peer-to-peer (P2P) ROS 2 topics without a central server or pre-known map.

---

## Simulation Demo (`10_Drone_Swarm.mp4`)

- **Video:** [`10_Drone_Swarm.mp4`](./10_Drone_Swarm.mp4) (6× timelapse of 10 `gz_x500_depth` quadcopters exploring and partitioning the `24m × 24m` obstacle arena at a shared altitude `z = 2.5m` with live passive observer reconstruction).

---

## Project Architecture & Repository Files

1. **Layer 1 — Probabilistic Depth Perception (`0.25m` Fine Grid):** Parses `StereoOV7251` `PointCloud2` streams with attitude gating (`|roll|, |pitch| <= 0.22 rad`), relative wall-band slicing, and 25-ray Bayesian log-odds raycasting (`-0.40` free, `+0.85` obstacle hit) with peer filtering (`< 0.70m`).
2. **Layer 2 — Dual Circular C-Space & Sub-Cell Centroiding:** Applies 8-neighbor despeckling and circular Minkowski dilation (`0.56m` normal radius, `0.50m` tight doorway fallback), sub-cell centroid target placement, and BFS unreachable corner pruning.
3. **Layer 3 — Two-Tier Online Coverage Planner (`cop_for_par`):** Combines greedy Boustrophedon sweep chaining (Tier 1) with turn- and revisit-weighted Dijkstra inside `W_G ∪ W_C` (Tier 2).
4. **Layer 4 — Bounded P2P Coordination & Mutual Fault Tolerance:** Shares pose and upcoming 6 waypoints on `/swarm/intent` (5 Hz) and incremental `free`/`obs`/`cov` deltas on `/swarm/map_delta` (2 Hz, bounded to `gossip_k = 6` nearest neighbors for `N > 6`), with radial Voronoi sector dispersion and 3.0s heartbeat-loss takeover.
5. **Layer 5 — Flight Control & Safety Shields:** Includes a 360° startup yaw scan, C-space-verified lateral peer collision avoidance, reflexive depth braking, and a 20 Hz PX4 Offboard bridge (`0.85m` carrot clamp + dynamic `MAV_SYS_ID` detection).

### Files in This Repository

| File | Description |
| :--- | :--- |
| `decent_concpp_brain.py` | Symmetric onboard mapping, dual C-space, 2-tier ConCPP planner, and P2P swarm sync node. |
| `decent_px4_bridge.py` | 20 Hz PX4 Offboard bridge converting ENU targets to PX4 NED `TrajectorySetpoint` commands. |
| `swarm_observer.py` | Read-only passive Matplotlib + ROS 2 live observer (zero actuator control). |
| `aerial_ondemcpp_arena.sdf` | `24m × 24m` multi-zone cluttered Gazebo Harmonic world (perimeter walls, SW chicanes, SE pillars, NW enclosed room, NE U-trap). |
| `decent3_uav*_metrics.csv` | Empirical per-UAV telemetry logs from 3-drone decentralized runs. |
| `decent10_uav*_metrics.csv` | Empirical per-UAV telemetry logs from 10-drone decentralized runs. |
| `decentralized_concpp_technical_report.pdf` | Full engineering report covering mathematical formulation, architecture, and scaling results. |
| `10_Drone_Swarm.mp4` | Recorded side-by-side Gazebo + Passive Observer video of the 10-drone decentralized run. |

---

## Prerequisites & Project Setup

1. **Operating System & ROS 2:**
   - Ubuntu 22.04 / 24.04 with **ROS 2 Humble** installed (`/opt/ros/humble`).
2. **Simulator, Autopilot & DDS:**
   - **Gazebo Harmonic** (`GZ_VERSION=harmonic`, `GZ_PARTITION=default`) and `ros_gz_bridge` (`~/ros_gz_harmonic_ws`).
   - **PX4 Autopilot SITL** (`~/PX4-Autopilot`, `gz_x500_depth` model) and `px4_msgs` (`~/px4_ros2_ws`).
   - **Micro XRCE-DDS Agent** (`MicroXRCEAgent`).
3. **QGroundControl (Required for Offboard Control):**
   - **QGroundControl (QGC) must be launched and running before starting the simulation and offboard control nodes.**
   - QGC provides the active Ground Control Station (GCS) MAVLink heartbeat required by PX4 SITL so that all spawned UAV instances (`-i 1..10`) pass GCS link checks and accept `OFFBOARD` mode switching and arming commands.
4. **Python Dependencies:**
   ```bash
   pip install numpy matplotlib
