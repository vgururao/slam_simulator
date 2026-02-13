"""
EKF SLAM implementation with known data association.

State vector: [x, y, theta, lm1_x, lm1_y, lm2_x, lm2_y, ...]
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class SLAMConfig:
    """Configuration for EKF SLAM."""
    # Motion noise (process noise for robot)
    motion_noise_v: float = 0.1  # Linear velocity noise std
    motion_noise_omega: float = 0.05  # Angular velocity noise std

    # Measurement noise
    measurement_noise_range: float = 0.1  # Range measurement noise std
    measurement_noise_bearing: float = 0.05  # Bearing measurement noise std

    # Initial uncertainties
    initial_landmark_uncertainty: float = 1.0  # Initial landmark position uncertainty


class EKFSLAM:
    """
    Extended Kalman Filter SLAM with known data association.

    Maintains a joint state estimate of robot pose and landmark positions.
    """

    def __init__(self, config: Optional[SLAMConfig] = None):
        self.config = config or SLAMConfig()

        # State: [x, y, theta, lm1_x, lm1_y, lm2_x, lm2_y, ...]
        self.state = np.array([0.0, 0.0, 0.0])

        # Covariance matrix
        self.covariance = np.diag([0.01, 0.01, 0.01])

        # Landmark tracking: landmark_id -> index in state vector
        self.landmark_indices: Dict[int, int] = {}

        # History for visualization
        self.pose_history: List[Tuple[float, float, float]] = []

    @property
    def robot_pose(self) -> np.ndarray:
        """Get the estimated robot pose [x, y, theta]."""
        return self.state[:3].copy()

    @property
    def robot_covariance(self) -> np.ndarray:
        """Get the robot pose covariance (3x3)."""
        return self.covariance[:3, :3].copy()

    @property
    def num_landmarks(self) -> int:
        """Number of landmarks in the map."""
        return len(self.landmark_indices)

    def initialize(self, x: float, y: float, theta: float):
        """Initialize the filter with robot pose."""
        self.state = np.array([x, y, theta])
        self.covariance = np.diag([0.01, 0.01, 0.01])
        self.landmark_indices = {}
        self.pose_history = [(x, y, theta)]

    def predict(self, v: float, omega: float, dt: float):
        """
        EKF prediction step: propagate robot pose using motion model.

        Args:
            v: Linear velocity command
            omega: Angular velocity command
            dt: Time step
        """
        theta = self.state[2]
        n = len(self.state)

        # Motion model
        if abs(omega) < 1e-6:
            # Straight line motion
            dx = v * np.cos(theta) * dt
            dy = v * np.sin(theta) * dt
            dtheta = 0.0
        else:
            # Arc motion
            dx = v / omega * (np.sin(theta + omega * dt) - np.sin(theta))
            dy = v / omega * (np.cos(theta) - np.cos(theta + omega * dt))
            dtheta = omega * dt

        # Update state
        self.state[0] += dx
        self.state[1] += dy
        self.state[2] = self._normalize_angle(self.state[2] + dtheta)

        # Jacobian of motion model w.r.t. state (only affects robot pose)
        if abs(omega) < 1e-6:
            G_robot = np.array([
                [1, 0, -v * np.sin(theta) * dt],
                [0, 1, v * np.cos(theta) * dt],
                [0, 0, 1]
            ])
        else:
            G_robot = np.array([
                [1, 0, v / omega * (np.cos(theta + omega * dt) - np.cos(theta))],
                [0, 1, v / omega * (np.sin(theta + omega * dt) - np.sin(theta))],
                [0, 0, 1]
            ])

        # Full Jacobian (landmarks don't move)
        G = np.eye(n)
        G[:3, :3] = G_robot

        # Jacobian w.r.t. control noise
        if abs(omega) < 1e-6:
            V = np.array([
                [np.cos(theta) * dt, 0],
                [np.sin(theta) * dt, 0],
                [0, dt]
            ])
        else:
            V = np.array([
                [(-np.sin(theta) + np.sin(theta + omega * dt)) / omega,
                 v * (np.sin(theta) - np.sin(theta + omega * dt)) / omega**2 +
                 v * np.cos(theta + omega * dt) * dt / omega],
                [(np.cos(theta) - np.cos(theta + omega * dt)) / omega,
                 v * (-np.cos(theta) + np.cos(theta + omega * dt)) / omega**2 +
                 v * np.sin(theta + omega * dt) * dt / omega],
                [0, dt]
            ])

        # Control noise covariance
        M = np.diag([
            (self.config.motion_noise_v * abs(v) + 0.01)**2,
            (self.config.motion_noise_omega * abs(omega) + 0.01)**2
        ])

        # Update covariance
        # P = G @ P @ G.T + [V @ M @ V.T, 0; 0, 0]
        robot_noise = V @ M @ V.T
        self.covariance = G @ self.covariance @ G.T
        self.covariance[:3, :3] += robot_noise

        # Record history
        self.pose_history.append(tuple(self.state[:3]))

    def update(self, observations: List[Tuple[int, float, float]]):
        """
        EKF update step: incorporate landmark observations.

        Args:
            observations: List of (landmark_id, range, bearing) tuples
        """
        for landmark_id, measured_range, measured_bearing in observations:
            if landmark_id not in self.landmark_indices:
                # New landmark - initialize it
                self._initialize_landmark(landmark_id, measured_range, measured_bearing)
            else:
                # Known landmark - update
                self._update_with_landmark(landmark_id, measured_range, measured_bearing)

    def _initialize_landmark(self, landmark_id: int, r: float, bearing: float):
        """Initialize a new landmark in the state vector."""
        x, y, theta = self.state[:3]

        # Compute landmark position from observation
        lm_x = x + r * np.cos(theta + bearing)
        lm_y = y + r * np.sin(theta + bearing)

        # Add landmark to state
        self.state = np.append(self.state, [lm_x, lm_y])

        # Store index
        lm_index = len(self.state) - 2
        self.landmark_indices[landmark_id] = lm_index

        # Expand covariance matrix
        n = len(self.state)
        new_cov = np.zeros((n, n))
        new_cov[:n-2, :n-2] = self.covariance

        # Initialize landmark covariance
        # Jacobian of landmark position w.r.t. robot pose and measurement
        c = np.cos(theta + bearing)
        s = np.sin(theta + bearing)

        # Landmark position w.r.t. robot pose
        G_robot = np.array([
            [1, 0, -r * s],
            [0, 1, r * c]
        ])

        # Landmark position w.r.t. measurement
        G_meas = np.array([
            [c, -r * s],
            [s, r * c]
        ])

        # Measurement noise
        R = np.diag([
            self.config.measurement_noise_range**2,
            self.config.measurement_noise_bearing**2
        ])

        # Landmark-landmark covariance
        lm_cov = G_robot @ self.covariance[:3, :3] @ G_robot.T + G_meas @ R @ G_meas.T
        new_cov[n-2:n, n-2:n] = lm_cov

        # Landmark-robot cross-covariance
        cross_cov = G_robot @ self.covariance[:3, :3]
        new_cov[n-2:n, :3] = cross_cov
        new_cov[:3, n-2:n] = cross_cov.T

        # Landmark cross-covariance with other landmarks
        for other_id, other_idx in self.landmark_indices.items():
            if other_id != landmark_id:
                cross = G_robot @ self.covariance[:3, other_idx:other_idx+2]
                new_cov[n-2:n, other_idx:other_idx+2] = cross
                new_cov[other_idx:other_idx+2, n-2:n] = cross.T

        self.covariance = new_cov

    def _update_with_landmark(self, landmark_id: int, measured_range: float, measured_bearing: float):
        """Update state using observation of known landmark."""
        lm_idx = self.landmark_indices[landmark_id]

        x, y, theta = self.state[:3]
        lm_x, lm_y = self.state[lm_idx:lm_idx+2]

        # Predicted measurement
        dx = lm_x - x
        dy = lm_y - y
        q = dx**2 + dy**2
        sqrt_q = np.sqrt(q)

        predicted_range = sqrt_q
        predicted_bearing = self._normalize_angle(np.arctan2(dy, dx) - theta)

        # Innovation (measurement residual)
        innovation = np.array([
            measured_range - predicted_range,
            self._normalize_angle(measured_bearing - predicted_bearing)
        ])

        # Jacobian of measurement model
        n = len(self.state)
        H = np.zeros((2, n))

        # w.r.t. robot pose
        H[0, 0] = -dx / sqrt_q  # dr/dx
        H[0, 1] = -dy / sqrt_q  # dr/dy
        H[0, 2] = 0             # dr/dtheta

        H[1, 0] = dy / q        # dbearing/dx
        H[1, 1] = -dx / q       # dbearing/dy
        H[1, 2] = -1            # dbearing/dtheta

        # w.r.t. landmark position
        H[0, lm_idx] = dx / sqrt_q      # dr/dlm_x
        H[0, lm_idx+1] = dy / sqrt_q    # dr/dlm_y

        H[1, lm_idx] = -dy / q          # dbearing/dlm_x
        H[1, lm_idx+1] = dx / q         # dbearing/dlm_y

        # Measurement noise covariance
        R = np.diag([
            self.config.measurement_noise_range**2,
            self.config.measurement_noise_bearing**2
        ])

        # Kalman gain
        S = H @ self.covariance @ H.T + R
        K = self.covariance @ H.T @ np.linalg.inv(S)

        # Update state
        self.state = self.state + K @ innovation
        self.state[2] = self._normalize_angle(self.state[2])

        # Update covariance (Joseph form for numerical stability)
        I_KH = np.eye(n) - K @ H
        self.covariance = I_KH @ self.covariance @ I_KH.T + K @ R @ K.T

    def get_landmark_estimate(self, landmark_id: int) -> Optional[Tuple[float, float, np.ndarray]]:
        """
        Get estimated position and covariance for a landmark.

        Returns:
            (x, y, 2x2 covariance) or None if landmark not seen
        """
        if landmark_id not in self.landmark_indices:
            return None

        idx = self.landmark_indices[landmark_id]
        x, y = self.state[idx:idx+2]
        cov = self.covariance[idx:idx+2, idx:idx+2]

        return x, y, cov

    def get_all_landmarks(self) -> List[Tuple[int, float, float, np.ndarray]]:
        """
        Get all landmark estimates.

        Returns:
            List of (id, x, y, 2x2 covariance)
        """
        landmarks = []
        for lm_id, idx in self.landmark_indices.items():
            x, y = self.state[idx:idx+2]
            cov = self.covariance[idx:idx+2, idx:idx+2]
            landmarks.append((lm_id, x, y, cov))
        return landmarks

    def get_state_dict(self) -> dict:
        """Return state as dictionary for serialization."""
        pose = self.robot_pose
        pose_cov = self.robot_covariance

        landmarks = []
        for lm_id, idx in self.landmark_indices.items():
            x, y = self.state[idx:idx+2]
            cov = self.covariance[idx:idx+2, idx:idx+2]
            landmarks.append({
                "id": lm_id,
                "x": float(x),
                "y": float(y),
                "cov_xx": float(cov[0, 0]),
                "cov_xy": float(cov[0, 1]),
                "cov_yy": float(cov[1, 1])
            })

        return {
            "pose": {
                "x": float(pose[0]),
                "y": float(pose[1]),
                "theta": float(pose[2])
            },
            "pose_covariance": {
                "xx": float(pose_cov[0, 0]),
                "xy": float(pose_cov[0, 1]),
                "yy": float(pose_cov[1, 1]),
                "xtheta": float(pose_cov[0, 2]),
                "ytheta": float(pose_cov[1, 2]),
                "thetatheta": float(pose_cov[2, 2])
            },
            "landmarks": landmarks,
            "trajectory": [(float(x), float(y)) for x, y, _ in self.pose_history]
        }

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle


def covariance_ellipse(cov: np.ndarray, n_std: float = 2.0, n_points: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute ellipse points from 2x2 covariance matrix.

    Args:
        cov: 2x2 covariance matrix
        n_std: Number of standard deviations for ellipse size
        n_points: Number of points to generate

    Returns:
        (x_points, y_points): Arrays of ellipse coordinates (centered at origin)
    """
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Ensure positive eigenvalues
    eigenvalues = np.maximum(eigenvalues, 1e-6)

    # Generate ellipse points
    theta = np.linspace(0, 2 * np.pi, n_points)
    circle = np.array([np.cos(theta), np.sin(theta)])

    # Scale by eigenvalues and rotate by eigenvectors
    transform = eigenvectors @ np.diag(n_std * np.sqrt(eigenvalues))
    ellipse = transform @ circle

    return ellipse[0], ellipse[1]
