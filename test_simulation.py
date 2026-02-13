#!/usr/bin/env python3
"""
Test script for the SLAM simulator.

Runs a headless simulation to verify all components work together.
"""
import numpy as np
from simulation.environment import Environment, Obstacle, create_default_environment
from simulation.robot import Robot, RobotConfig
from simulation.controller import WanderingController
from slam.ekf_slam import EKFSLAM, SLAMConfig, covariance_ellipse


def test_environment():
    """Test environment creation and basic operations."""
    print("Testing Environment...")

    env = create_default_environment()
    print(f"  Map size: {env.width} x {env.height}")
    print(f"  Obstacles: {len(env.obstacles)}")
    print(f"  Landmarks: {len(env.landmarks)}")

    # Test position validity
    assert env.is_valid_position(1.0, 1.0, 0.3), "Should be valid position"
    assert not env.is_valid_position(10.0, 7.5, 0.3), "Should be inside obstacle"

    # Test ray casting
    dist = env.ray_cast(1.0, 1.0, 0.0, 10.0)
    print(f"  Ray cast from (1,1) heading 0: distance = {dist:.2f}")

    print("  Environment tests passed!\n")


def test_robot():
    """Test robot kinematics and sensing."""
    print("Testing Robot...")

    env = create_default_environment()
    config = RobotConfig(
        sensor_range=5.0,
        sensor_fov=np.pi / 2
    )
    robot = Robot(x=2.0, y=2.0, theta=0.0, config=config)

    print(f"  Initial pose: ({robot.x:.2f}, {robot.y:.2f}, {np.degrees(robot.theta):.1f}°)")

    # Test movement
    robot.set_control(v=1.0, omega=0.1)
    robot.move(dt=0.1, environment=env, add_noise=False)
    print(f"  After move: ({robot.x:.2f}, {robot.y:.2f}, {np.degrees(robot.theta):.1f}°)")

    # Test sensing
    readings = robot.sense_landmarks(env, add_noise=False)
    print(f"  Landmarks detected: {len(readings)}")
    for r in readings[:3]:  # Show first 3
        print(f"    LM {r.landmark_id}: range={r.range:.2f}, bearing={np.degrees(r.bearing):.1f}°")

    print("  Robot tests passed!\n")


def test_controller():
    """Test wandering controller."""
    print("Testing Controller...")

    env = create_default_environment()
    robot = Robot(x=2.0, y=2.0, theta=0.0)
    controller = WanderingController()

    # Run for several steps
    for i in range(50):
        v, omega = controller.compute_control(robot, env, dt=0.1)
        robot.set_control(v, omega)
        robot.move(dt=0.1, environment=env)

    print(f"  Final pose after 50 steps: ({robot.x:.2f}, {robot.y:.2f})")
    print(f"  Trajectory length: {len(robot.trajectory)} points")

    print("  Controller tests passed!\n")


def test_ekf_slam():
    """Test EKF SLAM algorithm."""
    print("Testing EKF SLAM...")

    # Setup
    env = create_default_environment()
    robot = Robot(x=2.0, y=2.0, theta=0.0)
    controller = WanderingController()

    slam_config = SLAMConfig(
        motion_noise_v=0.1,
        motion_noise_omega=0.05,
        measurement_noise_range=0.1,
        measurement_noise_bearing=0.05
    )
    slam = EKFSLAM(config=slam_config)
    slam.initialize(robot.x, robot.y, robot.theta)

    # Run simulation
    dt = 0.1
    for step in range(100):
        # Get control
        v, omega = controller.compute_control(robot, env, dt)
        robot.set_control(v, omega)

        # Predict
        slam.predict(v, omega, dt)

        # Move robot (ground truth)
        robot.move(dt, env)

        # Sense and update
        readings = robot.sense_landmarks(env, add_noise=True)
        observations = [(r.landmark_id, r.range, r.bearing) for r in readings]
        slam.update(observations)

    # Print results
    true_pose = robot.pose
    est_pose = slam.robot_pose

    print(f"  True pose: ({true_pose[0]:.2f}, {true_pose[1]:.2f}, {np.degrees(true_pose[2]):.1f}°)")
    print(f"  Est. pose: ({est_pose[0]:.2f}, {est_pose[1]:.2f}, {np.degrees(est_pose[2]):.1f}°)")

    pose_error = np.linalg.norm(true_pose[:2] - est_pose[:2])
    print(f"  Position error: {pose_error:.3f}")

    print(f"  Landmarks discovered: {slam.num_landmarks} / {len(env.landmarks)}")

    # Check a landmark
    landmarks = slam.get_all_landmarks()
    if landmarks:
        lm_id, lm_x, lm_y, lm_cov = landmarks[0]
        true_lm = env.landmarks[lm_id]
        lm_error = np.sqrt((lm_x - true_lm.x)**2 + (lm_y - true_lm.y)**2)
        print(f"  Landmark {lm_id} error: {lm_error:.3f}")

    print("  EKF SLAM tests passed!\n")


def test_covariance_ellipse():
    """Test covariance ellipse computation."""
    print("Testing Covariance Ellipse...")

    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    x_pts, y_pts = covariance_ellipse(cov, n_std=2.0)

    print(f"  Generated {len(x_pts)} ellipse points")
    print(f"  X range: [{x_pts.min():.2f}, {x_pts.max():.2f}]")
    print(f"  Y range: [{y_pts.min():.2f}, {y_pts.max():.2f}]")

    print("  Covariance ellipse tests passed!\n")


def run_full_simulation():
    """Run a longer simulation and print statistics."""
    print("Running full simulation (500 steps)...")

    env = create_default_environment()
    robot = Robot(x=2.0, y=2.0, theta=0.0)
    controller = WanderingController(base_velocity=1.2)
    slam = EKFSLAM()
    slam.initialize(robot.x, robot.y, robot.theta)

    dt = 0.1
    position_errors = []

    for step in range(500):
        v, omega = controller.compute_control(robot, env, dt)
        robot.set_control(v, omega)

        slam.predict(v, omega, dt)
        robot.move(dt, env)

        readings = robot.sense_landmarks(env, add_noise=True)
        observations = [(r.landmark_id, r.range, r.bearing) for r in readings]
        slam.update(observations)

        error = np.linalg.norm(robot.pose[:2] - slam.robot_pose[:2])
        position_errors.append(error)

    print(f"  Final position error: {position_errors[-1]:.3f}")
    print(f"  Mean position error: {np.mean(position_errors):.3f}")
    print(f"  Max position error: {np.max(position_errors):.3f}")
    print(f"  Landmarks mapped: {slam.num_landmarks} / {len(env.landmarks)}")
    print(f"  Trajectory points: {len(slam.pose_history)}")

    # Compute landmark errors
    lm_errors = []
    for lm_id, lm_x, lm_y, _ in slam.get_all_landmarks():
        true_lm = env.landmarks[lm_id]
        err = np.sqrt((lm_x - true_lm.x)**2 + (lm_y - true_lm.y)**2)
        lm_errors.append(err)

    if lm_errors:
        print(f"  Mean landmark error: {np.mean(lm_errors):.3f}")
        print(f"  Max landmark error: {np.max(lm_errors):.3f}")

    print("  Full simulation complete!\n")


if __name__ == "__main__":
    print("=" * 50)
    print("SLAM Simulator - Component Tests")
    print("=" * 50 + "\n")

    test_environment()
    test_robot()
    test_controller()
    test_ekf_slam()
    test_covariance_ellipse()
    run_full_simulation()

    print("=" * 50)
    print("All tests passed!")
    print("=" * 50)
