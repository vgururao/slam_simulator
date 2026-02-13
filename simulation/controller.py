"""
Controller module: wandering and navigation behaviors for the robot.
"""
import numpy as np
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .robot import Robot
    from .environment import Environment


class WanderingController:
    """
    A simple wandering controller that explores the environment.

    Behavior:
    - Move forward at constant speed
    - When obstacle detected ahead, turn away
    - Add random turns for exploration
    """

    def __init__(
        self,
        base_velocity: float = 1.0,
        turn_rate: float = 0.5,
        obstacle_threshold: float = 1.0,
        random_turn_probability: float = 0.02,
        random_turn_magnitude: float = 0.3
    ):
        self.base_velocity = base_velocity
        self.turn_rate = turn_rate
        self.obstacle_threshold = obstacle_threshold
        self.random_turn_probability = random_turn_probability
        self.random_turn_magnitude = random_turn_magnitude

        # State for smooth turning
        self._turning = False
        self._turn_direction = 0
        self._turn_timer = 0.0

    def compute_control(
        self,
        robot: 'Robot',
        environment: 'Environment',
        dt: float
    ) -> tuple[float, float]:
        """
        Compute velocity commands for wandering.

        Returns:
            (v, omega): Linear and angular velocity commands
        """
        # Check for obstacles ahead using ray casting
        front_dist = environment.ray_cast(
            robot.x, robot.y, robot.theta, self.obstacle_threshold * 2
        )

        # Check slightly to the sides as well
        left_dist = environment.ray_cast(
            robot.x, robot.y, robot.theta + 0.4, self.obstacle_threshold * 1.5
        )
        right_dist = environment.ray_cast(
            robot.x, robot.y, robot.theta - 0.4, self.obstacle_threshold * 1.5
        )

        v = self.base_velocity
        omega = 0.0

        # Handle ongoing turn
        if self._turning:
            self._turn_timer -= dt
            if self._turn_timer <= 0:
                self._turning = False
            else:
                omega = self._turn_direction * self.turn_rate
                v = self.base_velocity * 0.5  # Slow down while turning
                return v, omega

        # Check if we need to turn due to obstacles
        if front_dist < self.obstacle_threshold:
            # Obstacle ahead - turn towards more open side
            self._turning = True
            self._turn_timer = np.random.uniform(0.5, 1.5)

            if left_dist > right_dist:
                self._turn_direction = 1  # Turn left
            elif right_dist > left_dist:
                self._turn_direction = -1  # Turn right
            else:
                self._turn_direction = np.random.choice([-1, 1])

            omega = self._turn_direction * self.turn_rate
            v = self.base_velocity * 0.3

        elif left_dist < self.obstacle_threshold * 0.7:
            # Obstacle on left - gentle right turn
            omega = -self.turn_rate * 0.5

        elif right_dist < self.obstacle_threshold * 0.7:
            # Obstacle on right - gentle left turn
            omega = self.turn_rate * 0.5

        elif np.random.random() < self.random_turn_probability:
            # Random turn for exploration
            omega = np.random.uniform(
                -self.random_turn_magnitude,
                self.random_turn_magnitude
            )

        return v, omega

    def reset(self):
        """Reset controller state."""
        self._turning = False
        self._turn_direction = 0
        self._turn_timer = 0.0


class GoalController:
    """
    A goal-seeking controller that navigates to target positions.

    Uses simple proportional control with obstacle avoidance.
    """

    def __init__(
        self,
        max_velocity: float = 1.5,
        position_gain: float = 1.0,
        heading_gain: float = 2.0,
        goal_tolerance: float = 0.3,
        obstacle_threshold: float = 1.0
    ):
        self.max_velocity = max_velocity
        self.position_gain = position_gain
        self.heading_gain = heading_gain
        self.goal_tolerance = goal_tolerance
        self.obstacle_threshold = obstacle_threshold

        self.goal: Optional[tuple[float, float]] = None

    def set_goal(self, x: float, y: float):
        """Set the target position."""
        self.goal = (x, y)

    def clear_goal(self):
        """Clear the current goal."""
        self.goal = None

    def at_goal(self, robot: 'Robot') -> bool:
        """Check if robot has reached the goal."""
        if self.goal is None:
            return True
        dx = self.goal[0] - robot.x
        dy = self.goal[1] - robot.y
        return np.sqrt(dx**2 + dy**2) < self.goal_tolerance

    def compute_control(
        self,
        robot: 'Robot',
        environment: 'Environment',
        dt: float
    ) -> tuple[float, float]:
        """
        Compute velocity commands to reach goal.

        Returns:
            (v, omega): Linear and angular velocity commands
        """
        if self.goal is None or self.at_goal(robot):
            return 0.0, 0.0

        # Direction to goal
        dx = self.goal[0] - robot.x
        dy = self.goal[1] - robot.y
        distance = np.sqrt(dx**2 + dy**2)
        goal_angle = np.arctan2(dy, dx)

        # Heading error
        heading_error = self._normalize_angle(goal_angle - robot.theta)

        # Check for obstacles
        front_dist = environment.ray_cast(
            robot.x, robot.y, robot.theta, self.obstacle_threshold * 2
        )

        if front_dist < self.obstacle_threshold and abs(heading_error) < np.pi/3:
            # Obstacle in the way - turn more aggressively
            omega = np.sign(heading_error) * self.heading_gain * 1.5
            v = self.max_velocity * 0.3
        else:
            # Normal goal seeking
            omega = self.heading_gain * heading_error

            # Velocity based on alignment and distance
            alignment = np.cos(heading_error)
            v = self.position_gain * distance * max(0, alignment)
            v = min(v, self.max_velocity)

            # Slow down near goal
            if distance < 1.0:
                v *= distance

        return v, omega

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
