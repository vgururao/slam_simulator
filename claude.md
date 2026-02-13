# SLAM Simulator Project

A Python-based 2D SLAM simulator for demonstrating and visualizing robotic navigation algorithms, starting with EKF SLAM.

## Project Overview

**Goal**: Educational simulator showing how SLAM algorithms work in a continuous 2D environment with a mobile robot equipped with range-bearing sensors.

**Tech Stack**:
- Backend: FastAPI (Python) with WebSocket for real-time updates
- Frontend: Vanilla JS + HTML5 Canvas (no build step)
- Math: NumPy for matrix operations
- Geometry: Shapely for polygon/ray intersection

## Architecture

```
slam_simulator/
├── server.py              # FastAPI app, WebSocket handler
├── simulation/
│   ├── __init__.py
│   ├── environment.py     # Map, obstacles, landmarks
│   ├── robot.py           # Kinematics, sensor model
│   ├── ray_casting.py     # Range sensor simulation
│   └── controller.py      # Wandering/navigation behavior
├── slam/
│   ├── __init__.py
│   ├── ekf_slam.py        # EKF SLAM implementation
│   └── utils.py           # Angle wrapping, covariance ellipses
├── static/
│   ├── index.html         # Main page layout
│   ├── style.css          # Styling
│   ├── canvas.js          # Map/robot rendering
│   └── controls.js        # Parameter panel logic
└── requirements.txt
```

## Core Design Decisions

### Environment
- Rectangular map with polygonal obstacles
- Point landmarks (can be obstacle corners or explicit markers)
- Landmarks have unique IDs for data association

### Robot Model
Unicycle kinematics with velocity (v) and angular velocity (ω) control:
```
x' = x + v·cos(θ)·dt
y' = y + v·sin(θ)·dt
θ' = θ + ω·dt
```
- Robot represented as small circle with heading indicator
- Collision detection with obstacles

### Sensor Model
Forward-facing range-bearing sensor:
- Configurable max range and field of view (FOV)
- Detects landmarks within FOV, returns (range, bearing) + Gaussian noise
- Sensor noise parameters: σ_range, σ_bearing

### EKF SLAM
State vector: [x, y, θ, lm1_x, lm1_y, lm2_x, lm2_y, ...]
- Prediction step: propagate robot pose with motion model
- Update step: correct state using landmark observations
- Maintains full covariance matrix for uncertainty
- Known data association (landmark IDs provided by sensor)

## Visualization Elements

### Main Canvas
- Map boundary and obstacle polygons (gray fill)
- True robot pose: solid circle with heading line
- Estimated robot pose: outlined circle (different color)
- True landmarks: small filled circles
- Estimated landmarks: circles with 2σ uncertainty ellipses
- Trajectory: true path (solid) vs estimated path (dashed)
- Sensor FOV cone (optional, toggleable)

### Side Panel Parameters
| Category | Parameters |
|----------|------------|
| Simulation | dt, playback speed, pause/play/reset |
| Robot | max velocity, max angular velocity |
| Sensor | range, FOV angle, σ_range, σ_bearing |
| Motion Noise | σ_velocity, σ_angular |
| Display | show true pose, show uncertainty, show FOV |

## Implementation Phases

### Phase 1: Core Simulation - COMPLETE
- [x] Environment class with map and obstacles
- [x] Robot class with kinematics
- [x] Range-bearing sensor simulation
- [x] Basic wandering controller

### Phase 2: EKF SLAM - COMPLETE
- [x] EKF state representation
- [x] Prediction step (motion model)
- [x] Update step (observation model)
- [x] Landmark initialization
- [x] Covariance management

### Phase 3: Web Interface - COMPLETE
- [x] FastAPI server with WebSocket
- [x] HTML layout with canvas + side panel
- [x] Canvas rendering (map, robot, landmarks)
- [x] Real-time state streaming

### Phase 4: Interactivity - COMPLETE
- [x] Parameter controls (sliders, inputs)
- [x] Simulation controls (play/pause/reset)
- [x] Trajectory visualization
- [x] Uncertainty ellipse rendering

## API Design

### WebSocket Messages (server → client)
```json
{
  "type": "state",
  "data": {
    "time": 0.0,
    "true_pose": [x, y, theta],
    "estimated_pose": [x, y, theta],
    "landmarks_true": [[id, x, y], ...],
    "landmarks_estimated": [[id, x, y, cov_xx, cov_xy, cov_yy], ...],
    "trajectory_true": [[x, y], ...],
    "trajectory_estimated": [[x, y], ...],
    "sensor_readings": [[range, bearing, landmark_id], ...],
    "pose_covariance": [cov_xx, cov_xy, cov_yy, cov_xtheta, cov_ytheta, cov_thetatheta]
  }
}
```

### WebSocket Messages (client → server)
```json
{"type": "set_param", "name": "sensor_range", "value": 5.0}
{"type": "control", "action": "pause|play|reset|step"}
{"type": "set_velocity", "v": 1.0, "omega": 0.1}
```

## Default Configuration

```python
DEFAULT_CONFIG = {
    "map_width": 20.0,
    "map_height": 15.0,
    "robot_radius": 0.3,
    "sensor_range": 5.0,
    "sensor_fov": 90.0,  # degrees
    "sensor_noise_range": 0.1,
    "sensor_noise_bearing": 0.05,  # radians
    "motion_noise_v": 0.02,
    "motion_noise_omega": 0.01,
    "dt": 0.1,
    "max_velocity": 2.0,
    "max_angular_velocity": 1.0,
}
```

## Next Session: Suggested Improvements

### Priority 1: Manual Robot Control
- Add WASD/arrow key control for manual driving
- Toggle between manual and autonomous wandering mode
- Useful for understanding how SLAM responds to deliberate movements

### Priority 2: Multiple Map Configurations
- Add dropdown to select different maps (open space, maze, cluttered)
- Allow custom landmark placement
- Map editor (click to add/remove obstacles)

### Priority 3: Particle Filter SLAM
- Implement FastSLAM for comparison with EKF
- Toggle between algorithms in UI
- Show particle cloud visualization

### Priority 4: Data Association
- Currently uses known landmark IDs (oracle)
- Implement nearest-neighbor data association
- Visualize association errors and their effect

### Priority 5: Metrics Dashboard
- Plot position error over time
- NEES (Normalized Estimation Error Squared) consistency check
- Landmark error statistics

## Running the Simulator
```bash
cd slam_simulator
pip install -r requirements.txt
python server.py
# Open http://127.0.0.1:8000
```

## Future Extensions (longer term)
- Graph-based SLAM (pose graph optimization)
- Occupancy grid mapping
- Path planning integration
- Multiple robots
- Loop closure detection
