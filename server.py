#!/usr/bin/env python3
"""
FastAPI server for the SLAM simulator.

Provides WebSocket interface for real-time simulation state streaming.
"""
import asyncio
import json
import numpy as np
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from simulation.environment import Environment, Obstacle, create_default_environment
from simulation.robot import Robot, RobotConfig
from simulation.controller import WanderingController
from slam.ekf_slam import EKFSLAM, SLAMConfig


class SimulationState:
    """Holds the current simulation state."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset simulation to initial state."""
        # Environment
        self.environment = create_default_environment()

        # Robot configuration
        self.robot_config = RobotConfig(
            radius=0.3,
            max_velocity=2.0,
            max_angular_velocity=1.0,
            sensor_range=5.0,
            sensor_fov=np.pi / 2,  # 90 degrees
            sensor_noise_range=0.1,
            sensor_noise_bearing=0.05,
            motion_noise_v=0.02,
            motion_noise_omega=0.01
        )

        # Robot (start in bottom-left area)
        self.robot = Robot(
            x=2.0, y=2.0, theta=0.0,
            config=self.robot_config
        )

        # Controller
        self.controller = WanderingController(
            base_velocity=1.0,
            turn_rate=0.8,
            obstacle_threshold=1.2
        )

        # EKF SLAM
        self.slam_config = SLAMConfig(
            motion_noise_v=0.1,
            motion_noise_omega=0.05,
            measurement_noise_range=0.1,
            measurement_noise_bearing=0.05
        )
        self.slam = EKFSLAM(config=self.slam_config)
        self.slam.initialize(self.robot.x, self.robot.y, self.robot.theta)

        # Simulation parameters
        self.dt = 0.1
        self.time = 0.0
        self.running = False
        self.speed = 1.0  # Playback speed multiplier

        # Trajectory histories (separate from SLAM for true trajectory)
        self.true_trajectory = [(self.robot.x, self.robot.y)]

    def step(self):
        """Execute one simulation step."""
        # Get control from wandering controller
        v, omega = self.controller.compute_control(
            self.robot, self.environment, self.dt
        )
        self.robot.set_control(v, omega)

        # EKF Predict
        self.slam.predict(v, omega, self.dt)

        # Move robot (ground truth)
        self.robot.move(self.dt, self.environment, add_noise=True)
        self.true_trajectory.append((self.robot.x, self.robot.y))

        # Sense landmarks
        readings = self.robot.sense_landmarks(self.environment, add_noise=True)

        # EKF Update
        observations = [(r.landmark_id, r.range, r.bearing) for r in readings]
        self.slam.update(observations)

        # Update time
        self.time += self.dt

    def get_state(self) -> dict:
        """Get current state for transmission to client."""
        slam_state = self.slam.get_state_dict()

        return {
            "type": "state",
            "data": {
                "time": self.time,
                "running": self.running,
                "true_pose": {
                    "x": self.robot.x,
                    "y": self.robot.y,
                    "theta": self.robot.theta
                },
                "estimated_pose": slam_state["pose"],
                "pose_covariance": slam_state["pose_covariance"],
                "landmarks_true": [
                    {"id": lm.id, "x": lm.x, "y": lm.y}
                    for lm in self.environment.landmarks
                ],
                "landmarks_estimated": slam_state["landmarks"],
                "trajectory_true": list(self.true_trajectory),
                "trajectory_estimated": slam_state["trajectory"],
                "robot_radius": self.robot_config.radius,
                "sensor_range": self.robot_config.sensor_range,
                "sensor_fov": self.robot_config.sensor_fov
            }
        }

    def get_environment_state(self) -> dict:
        """Get environment data (sent once on connection)."""
        return {
            "type": "environment",
            "data": self.environment.get_state()
        }

    def set_parameter(self, name: str, value: float):
        """Update a simulation parameter."""
        if name == "sensor_range":
            self.robot_config.sensor_range = value
            self.robot.config.sensor_range = value
        elif name == "sensor_fov":
            self.robot_config.sensor_fov = np.radians(value)
            self.robot.config.sensor_fov = np.radians(value)
        elif name == "sensor_noise_range":
            self.robot_config.sensor_noise_range = value
            self.robot.config.sensor_noise_range = value
            self.slam_config.measurement_noise_range = value
            self.slam.config.measurement_noise_range = value
        elif name == "sensor_noise_bearing":
            self.robot_config.sensor_noise_bearing = value
            self.robot.config.sensor_noise_bearing = value
            self.slam_config.measurement_noise_bearing = value
            self.slam.config.measurement_noise_bearing = value
        elif name == "motion_noise_v":
            self.robot_config.motion_noise_v = value
            self.robot.config.motion_noise_v = value
            self.slam_config.motion_noise_v = value
            self.slam.config.motion_noise_v = value
        elif name == "motion_noise_omega":
            self.robot_config.motion_noise_omega = value
            self.robot.config.motion_noise_omega = value
            self.slam_config.motion_noise_omega = value
            self.slam.config.motion_noise_omega = value
        elif name == "base_velocity":
            self.controller.base_velocity = value
        elif name == "speed":
            self.speed = max(0.1, min(5.0, value))
        elif name == "dt":
            self.dt = max(0.01, min(0.5, value))


# Global simulation state
sim_state = SimulationState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    yield


app = FastAPI(title="SLAM Simulator", lifespan=lifespan)

# Serve static files
static_path = Path(__file__).parent / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


@app.get("/")
async def root():
    """Serve the main page."""
    return FileResponse(static_path / "index.html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time simulation."""
    await websocket.accept()

    # Send environment data
    await websocket.send_json(sim_state.get_environment_state())

    # Send initial state
    await websocket.send_json(sim_state.get_state())

    try:
        # Start simulation loop task
        sim_task = asyncio.create_task(simulation_loop(websocket))

        # Handle incoming messages
        while True:
            try:
                data = await websocket.receive_json()
                await handle_message(websocket, data)
            except WebSocketDisconnect:
                break

    finally:
        sim_task.cancel()
        try:
            await sim_task
        except asyncio.CancelledError:
            pass


async def simulation_loop(websocket: WebSocket):
    """Run simulation and send state updates."""
    while True:
        if sim_state.running:
            sim_state.step()
            await websocket.send_json(sim_state.get_state())

        # Adjust delay based on speed
        delay = sim_state.dt / sim_state.speed
        await asyncio.sleep(delay)


async def handle_message(websocket: WebSocket, data: dict):
    """Handle incoming WebSocket message."""
    msg_type = data.get("type")

    if msg_type == "control":
        action = data.get("action")
        if action == "play":
            sim_state.running = True
        elif action == "pause":
            sim_state.running = False
        elif action == "reset":
            sim_state.reset()
            await websocket.send_json(sim_state.get_environment_state())
            await websocket.send_json(sim_state.get_state())
        elif action == "step":
            if not sim_state.running:
                sim_state.step()
                await websocket.send_json(sim_state.get_state())

    elif msg_type == "set_param":
        name = data.get("name")
        value = data.get("value")
        if name and value is not None:
            sim_state.set_parameter(name, float(value))

    elif msg_type == "get_state":
        await websocket.send_json(sim_state.get_state())

    elif msg_type == "get_params":
        # Send current parameters
        params = {
            "type": "params",
            "data": {
                "sensor_range": sim_state.robot_config.sensor_range,
                "sensor_fov": np.degrees(sim_state.robot_config.sensor_fov),
                "sensor_noise_range": sim_state.robot_config.sensor_noise_range,
                "sensor_noise_bearing": sim_state.robot_config.sensor_noise_bearing,
                "motion_noise_v": sim_state.robot_config.motion_noise_v,
                "motion_noise_omega": sim_state.robot_config.motion_noise_omega,
                "base_velocity": sim_state.controller.base_velocity,
                "speed": sim_state.speed,
                "dt": sim_state.dt
            }
        }
        await websocket.send_json(params)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
