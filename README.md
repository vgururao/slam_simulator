# SLAM Learning Platform

A pedagogical toolkit for understanding Simultaneous Localization and Mapping (SLAM) algorithms, progressing from interactive simulation to real-world robotics.

## Vision

SLAM is a foundational concept in robotics, but learning it typically requires either dense mathematical theory or expensive hardware. This project bridges that gap with a hands-on, visual approach:

- **See** how algorithms work through real-time 2D visualization
- **Experiment** with noise, sensor parameters, and map configurations
- **Compare** different approaches (EKF, particle filter, graph-based) side by side
- **Build** a physical robot running the same algorithms you learned in simulation

## Roadmap

### Phase 1: Interactive Simulator (Current)
A browser-based 2D simulator running locally.

- Continuous environment with polygonal obstacles
- Simulated range-bearing sensor with configurable noise
- EKF SLAM with live uncertainty visualization
- Adjustable parameters to see their effects in real-time

**Status**: Core EKF SLAM working. Web UI with real-time visualization complete.

### Phase 2: Hosted Web Platform
Deploy as a public educational resource.

- No installation required — runs in any browser
- Guided tutorials explaining each algorithm step
- Challenge scenarios (kidnapped robot, high noise, loop closure)
- Shareable configurations for classroom use

### Phase 3: ESP32 Robot Kit
Bridge simulation to reality with affordable hardware.

- Simple differential-drive robot with ultrasonic/ToF sensors
- ESP32 microcontroller running embedded SLAM
- Wireless visualization — same web UI shows real robot data
- Side-by-side comparison: simulation prediction vs actual robot

## Quick Start

```bash
cd slam_simulator
pip install -r requirements.txt
python server.py
# Open http://127.0.0.1:8000
```

**Controls**: Space (play), P (pause), S (step), R (reset)

## Algorithms

| Algorithm | Status | Description |
|-----------|--------|-------------|
| EKF SLAM | Done | Extended Kalman Filter with known data association |
| Particle Filter | Planned | FastSLAM with particle cloud visualization |
| Graph SLAM | Planned | Pose graph optimization with loop closure |

## License

MIT
