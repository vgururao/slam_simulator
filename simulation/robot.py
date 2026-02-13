"""
Robot module: unicycle kinematics and range-bearing sensor model.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .environment import Environment, Landmark


@dataclass
class SensorReading:
    """A single sensor reading of a landmark."""
    landmark_id: int
    range: float
    bearing: float  # Relative to robot heading


@dataclass
class RobotConfig:
    """Robot configuration parameters."""
    radius: float = 0.3
    max_velocity: float = 2.0
    max_angular_velocity: float = 1.0
    sensor_range: float = 5.0
    sensor_fov: float = np.pi / 2  # 90 degrees, centered on heading
    sensor_noise_range: float = 0.1
    sensor_noise_bearing: float = 0.05
    motion_noise_v: float = 0.02
    motion_noise_omega: float = 0.01


class Robot:
    """
    A circular robot with unicycle kinematics and a range-bearing sensor.

    State: [x, y, theta]
    Control: [v, omega] (linear velocity, angular velocity)
    """

    def __init__(
        self,
        x: float = 1.0,
        y: float = 1.0,
        theta: float = 0.0,
        config: Optional[RobotConfig] = None
    ):
        self.x = x
        self.y = y
        self.theta = theta
        self.config = config or RobotConfig()

        # Current control inputs
        self.v = 0.0
        self.omega = 0.0

        # Trajectory history
        self.trajectory: List[Tuple[float, float, float]] = [(x, y, theta)]

    @property
    def pose(self) -> np.ndarray:
        """Return pose as numpy array [x, y, theta]."""
        return np.array([self.x, self.y, self.theta])

    @property
    def position(self) -> np.ndarray:
        """Return position as numpy array [x, y]."""
        return np.array([self.x, self.y])

    def set_control(self, v: float, omega: float):
        """Set velocity commands (clamped to limits)."""
        self.v = np.clip(v, -self.config.max_velocity, self.config.max_velocity)
        self.omega = np.clip(
            omega,
            -self.config.max_angular_velocity,
            self.config.max_angular_velocity
        )

    def predict_motion(
        self,
        v: float,
        omega: float,
        dt: float,
        add_noise: bool = False
    ) -> Tuple[float, float, float]:
        """
        Predict next pose given control inputs.

        Returns:
            (dx, dy, dtheta): Change in pose
        """
        if add_noise:
            v = v + np.random.normal(0, self.config.motion_noise_v * abs(v) + 0.001)
            omega = omega + np.random.normal(0, self.config.motion_noise_omega * abs(omega) + 0.001)

        # Unicycle motion model
        if abs(omega) < 1e-6:
            # Straight line motion
            dx = v * np.cos(self.theta) * dt
            dy = v * np.sin(self.theta) * dt
            dtheta = 0.0
        else:
            # Arc motion
            dx = v / omega * (np.sin(self.theta + omega * dt) - np.sin(self.theta))
            dy = v / omega * (np.cos(self.theta) - np.cos(self.theta + omega * dt))
            dtheta = omega * dt

        return dx, dy, dtheta

    def move(
        self,
        dt: float,
        environment: 'Environment',
        add_noise: bool = True
    ) -> bool:
        """
        Move the robot according to current control inputs.

        Args:
            dt: Time step
            environment: Environment for collision checking

        Returns:
            True if move was successful, False if collision prevented movement
        """
        dx, dy, dtheta = self.predict_motion(self.v, self.omega, dt, add_noise)

        new_x = self.x + dx
        new_y = self.y + dy
        new_theta = self._normalize_angle(self.theta + dtheta)

        # Check collision
        if environment.is_valid_position(new_x, new_y, self.config.radius):
            self.x = new_x
            self.y = new_y
            self.theta = new_theta
            self.trajectory.append((self.x, self.y, self.theta))
            return True
        else:
            # Collision - don't move
            return False

    def sense_landmarks(
        self,
        environment: 'Environment',
        add_noise: bool = True
    ) -> List[SensorReading]:
        """
        Detect landmarks within sensor range and FOV.

        Returns:
            List of sensor readings (range, bearing, landmark_id)
        """
        readings = []

        for landmark in environment.landmarks:
            # Calculate range and bearing to landmark
            dx = landmark.x - self.x
            dy = landmark.y - self.y
            distance = np.sqrt(dx**2 + dy**2)

            # Check if within range
            if distance > self.config.sensor_range:
                continue

            # Calculate bearing relative to robot heading
            global_bearing = np.arctan2(dy, dx)
            relative_bearing = self._normalize_angle(global_bearing - self.theta)

            # Check if within FOV
            half_fov = self.config.sensor_fov / 2
            if abs(relative_bearing) > half_fov:
                continue

            # Check line of sight (no obstacle blocking)
            intersects, _ = environment.line_intersects_obstacle(
                self.x, self.y, landmark.x, landmark.y
            )
            if intersects:
                # Check if obstacle is between robot and landmark
                obstacle_dist = environment.ray_cast(
                    self.x, self.y, global_bearing, distance
                )
                if obstacle_dist < distance - 0.1:  # Small tolerance
                    continue

            # Add noise if requested
            if add_noise:
                noisy_range = distance + np.random.normal(
                    0, self.config.sensor_noise_range
                )
                noisy_bearing = relative_bearing + np.random.normal(
                    0, self.config.sensor_noise_bearing
                )
                noisy_range = max(0.01, noisy_range)  # Ensure positive range
            else:
                noisy_range = distance
                noisy_bearing = relative_bearing

            readings.append(SensorReading(
                landmark_id=landmark.id,
                range=noisy_range,
                bearing=noisy_bearing
            ))

        return readings

    def get_motion_jacobian(self, v: float, omega: float, dt: float) -> np.ndarray:
        """
        Compute Jacobian of motion model with respect to state.

        Returns:
            3x3 Jacobian matrix
        """
        if abs(omega) < 1e-6:
            # Straight line motion
            return np.array([
                [1, 0, -v * np.sin(self.theta) * dt],
                [0, 1, v * np.cos(self.theta) * dt],
                [0, 0, 1]
            ])
        else:
            # Arc motion
            return np.array([
                [1, 0, v / omega * (np.cos(self.theta + omega * dt) - np.cos(self.theta))],
                [0, 1, v / omega * (np.sin(self.theta + omega * dt) - np.sin(self.theta))],
                [0, 0, 1]
            ])

    def get_motion_noise_jacobian(self, v: float, omega: float, dt: float) -> np.ndarray:
        """
        Compute Jacobian of motion model with respect to control noise.

        Returns:
            3x2 Jacobian matrix (state x control)
        """
        theta = self.theta
        if abs(omega) < 1e-6:
            return np.array([
                [np.cos(theta) * dt, 0],
                [np.sin(theta) * dt, 0],
                [0, dt]
            ])
        else:
            return np.array([
                [(-np.sin(theta) + np.sin(theta + omega * dt)) / omega,
                 v * (np.sin(theta) - np.sin(theta + omega * dt)) / omega**2 + v * np.cos(theta + omega * dt) * dt / omega],
                [(np.cos(theta) - np.cos(theta + omega * dt)) / omega,
                 v * (-np.cos(theta) + np.cos(theta + omega * dt)) / omega**2 + v * np.sin(theta + omega * dt) * dt / omega],
                [0, dt]
            ])

    def reset(self, x: float, y: float, theta: float):
        """Reset robot to a new pose."""
        self.x = x
        self.y = y
        self.theta = theta
        self.v = 0.0
        self.omega = 0.0
        self.trajectory = [(x, y, theta)]

    def get_state(self) -> dict:
        """Return serializable state for visualization."""
        return {
            "x": self.x,
            "y": self.y,
            "theta": self.theta,
            "v": self.v,
            "omega": self.omega,
            "radius": self.config.radius,
            "sensor_range": self.config.sensor_range,
            "sensor_fov": self.config.sensor_fov
        }

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
