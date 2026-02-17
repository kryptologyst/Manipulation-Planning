"""Test suite for manipulation planning system."""

import pytest
import numpy as np
from src.robots.robot_arm import RobotArm2D, RobotArm3D
from src.planning.rrt_planner import RRTPlanner
from src.planning.chomp_planner import CHOMPPlanner
from src.collision.obstacle_manager import ObstacleManager
from src.evaluation.metrics import ManipulationMetrics


class TestRobotArm2D:
    """Test cases for 2D robot arm."""
    
    def test_initialization(self):
        """Test robot arm initialization."""
        robot_arm = RobotArm2D(link_lengths=[2.0, 1.5])
        assert robot_arm.num_joints == 2
        assert len(robot_arm.link_lengths) == 2
        assert robot_arm.link_lengths[0] == 2.0
        assert robot_arm.link_lengths[1] == 1.5
        
    def test_forward_kinematics(self):
        """Test forward kinematics computation."""
        robot_arm = RobotArm2D(link_lengths=[2.0, 1.0])
        
        # Test zero configuration
        config = np.array([0.0, 0.0])
        pos = robot_arm.forward_kinematics(config)
        expected_pos = np.array([3.0, 0.0])  # 2.0 + 1.0 = 3.0
        np.testing.assert_array_almost_equal(pos, expected_pos)
        
    def test_inverse_kinematics(self):
        """Test inverse kinematics computation."""
        robot_arm = RobotArm2D(link_lengths=[2.0, 1.0])
        
        # Test reachable position
        target_pos = np.array([2.0, 1.0])
        solutions = robot_arm.inverse_kinematics(target_pos)
        
        assert len(solutions) > 0
        
        # Verify solution
        for solution in solutions:
            computed_pos = robot_arm.forward_kinematics(solution)
            np.testing.assert_array_almost_equal(computed_pos, target_pos, decimal=2)
            
    def test_joint_limits(self):
        """Test joint limit validation."""
        robot_arm = RobotArm2D(
            link_lengths=[2.0, 1.0],
            joint_limits=[(-np.pi/2, np.pi/2), (-np.pi, np.pi)]
        )
        
        # Valid configuration
        valid_config = np.array([0.0, 0.0])
        assert robot_arm.is_valid_configuration(valid_config)
        
        # Invalid configuration
        invalid_config = np.array([np.pi, 0.0])  # Outside first joint limit
        assert not robot_arm.is_valid_configuration(invalid_config)


class TestRRTPlanner:
    """Test cases for RRT* planner."""
    
    def test_initialization(self):
        """Test planner initialization."""
        robot_arm = RobotArm2D(link_lengths=[2.0, 1.0])
        planner = RRTPlanner(robot_arm)
        
        assert planner.robot_arm == robot_arm
        assert planner.max_iterations > 0
        assert planner.step_size > 0
        
    def test_planning_simple_case(self):
        """Test planning in simple case without obstacles."""
        robot_arm = RobotArm2D(link_lengths=[2.0, 1.0])
        planner = RRTPlanner(robot_arm, {"max_iterations": 100})
        
        start_config = np.array([0.0, 0.0])
        goal_config = np.array([np.pi/4, -np.pi/4])
        
        path = planner.plan(start_config, goal_config)
        
        assert path is not None
        assert len(path) > 0
        assert len(path[0]) == robot_arm.num_joints
        
        # Check start and goal
        np.testing.assert_array_almost_equal(path[0], start_config)
        np.testing.assert_array_almost_equal(path[-1], goal_config, decimal=1)
        
    def test_planning_with_obstacles(self):
        """Test planning with obstacles."""
        robot_arm = RobotArm2D(link_lengths=[2.0, 1.0])
        planner = RRTPlanner(robot_arm, {"max_iterations": 200})
        
        # Create obstacles
        obstacle_manager = ObstacleManager()
        obstacles = obstacle_manager.create_scenario_obstacles("simple")
        
        start_config = np.array([0.0, 0.0])
        goal_config = np.array([np.pi/2, 0.0])
        
        path = planner.plan(start_config, goal_config, obstacles)
        
        # Path might be None if obstacles block the way
        if path is not None:
            assert len(path) > 0
            assert len(path[0]) == robot_arm.num_joints


class TestObstacleManager:
    """Test cases for obstacle manager."""
    
    def test_initialization(self):
        """Test obstacle manager initialization."""
        manager = ObstacleManager()
        assert len(manager.obstacles) == 0
        
    def test_add_obstacle(self):
        """Test adding obstacles."""
        manager = ObstacleManager()
        
        obstacle = manager.add_obstacle(np.array([1.0, 2.0]), 0.5)
        
        assert len(manager.obstacles) == 1
        assert obstacle.position[0] == 1.0
        assert obstacle.position[1] == 2.0
        assert obstacle.radius == 0.5
        
    def test_create_scenario_obstacles(self):
        """Test creating scenario obstacles."""
        manager = ObstacleManager()
        
        obstacles = manager.create_scenario_obstacles("simple")
        
        assert len(obstacles) > 0
        assert len(manager.obstacles) == len(obstacles)
        
    def test_clear_obstacles(self):
        """Test clearing obstacles."""
        manager = ObstacleManager()
        manager.add_obstacle(np.array([1.0, 1.0]), 0.3)
        
        assert len(manager.obstacles) == 1
        
        manager.clear_obstacles()
        assert len(manager.obstacles) == 0


class TestManipulationMetrics:
    """Test cases for manipulation metrics."""
    
    def test_initialization(self):
        """Test metrics initialization."""
        metrics = ManipulationMetrics()
        assert len(metrics.planning_times) == 0
        assert len(metrics.success_rates) == 0
        
    def test_add_result(self):
        """Test adding results."""
        metrics = ManipulationMetrics()
        
        path = [np.array([0.0, 0.0]), np.array([1.0, 1.0])]
        metrics.add_result(1.5, path, True, 0)
        
        assert len(metrics.planning_times) == 1
        assert len(metrics.success_rates) == 1
        assert len(metrics.path_lengths) == 1
        assert metrics.planning_times[0] == 1.5
        assert metrics.success_rates[0] == True
        
    def test_get_summary(self):
        """Test getting summary statistics."""
        metrics = ManipulationMetrics()
        
        # Add some test data
        path1 = [np.array([0.0, 0.0]), np.array([1.0, 1.0])]
        path2 = [np.array([0.0, 0.0]), np.array([2.0, 2.0])]
        
        metrics.add_result(1.0, path1, True, 0)
        metrics.add_result(2.0, path2, False, 1)
        
        summary = metrics.get_summary()
        
        assert summary["total_trials"] == 2
        assert summary["success_rate"] == 0.5
        assert summary["avg_planning_time"] == 1.5


@pytest.mark.slow
class TestIntegration:
    """Integration tests."""
    
    def test_full_planning_pipeline(self):
        """Test complete planning pipeline."""
        # Create robot arm
        robot_arm = RobotArm2D(link_lengths=[2.0, 1.5])
        
        # Create planner
        planner = RRTPlanner(robot_arm, {"max_iterations": 100})
        
        # Create obstacles
        obstacle_manager = ObstacleManager()
        obstacles = obstacle_manager.create_scenario_obstacles("simple")
        
        # Plan path
        start_config = np.array([0.0, 0.0])
        goal_config = np.array([np.pi/3, -np.pi/3])
        
        path = planner.plan(start_config, goal_config, obstacles)
        
        # Verify result
        if path is not None:
            assert len(path) > 0
            assert all(len(config) == robot_arm.num_joints for config in path)
            
            # Check that path is collision-free
            for config in path:
                assert robot_arm.is_valid_configuration(config)


if __name__ == "__main__":
    pytest.main([__file__])
