"""Main demonstration script for manipulation planning."""

import numpy as np
import matplotlib.pyplot as plt
import logging
import time
import random
from typing import List, Dict, Any

# Import our modules
from src.robots.robot_arm import RobotArm2D, RobotArm3D
from src.planning.rrt_planner import RRTPlanner
from src.planning.chomp_planner import CHOMPPlanner
from src.planning.trajectory_optimizer import TrajectoryOptimizer
from src.collision.obstacle_manager import ObstacleManager
from src.evaluation.benchmark import BenchmarkSuite
from src.evaluation.metrics import ManipulationMetrics
from src.utils.visualization import VisualizationManager
from src.utils.config import Config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)


def create_robot_arm() -> RobotArm2D:
    """Create a 2D robot arm for demonstration.
    
    Returns:
        Configured 2D robot arm.
    """
    # Create 2D robot arm with 2 joints
    link_lengths = [3.0, 2.0]
    joint_limits = [(-np.pi, np.pi), (-np.pi, np.pi)]
    
    robot_arm = RobotArm2D(
        link_lengths=link_lengths,
        joint_limits=joint_limits,
        name="demo_robot_2d"
    )
    
    logger.info(f"Created robot arm with {robot_arm.num_joints} joints")
    return robot_arm


def create_planners(robot_arm: RobotArm2D) -> Dict[str, Any]:
    """Create planning algorithms.
    
    Args:
        robot_arm: Robot arm model.
        
    Returns:
        Dictionary of planners.
    """
    planners = {}
    
    # RRT* planner
    rrt_config = {
        "max_iterations": 500,
        "step_size": 0.1,
        "goal_threshold": 0.1,
        "rewire_radius": 0.3
    }
    planners["RRT*"] = RRTPlanner(robot_arm, rrt_config)
    
    # CHOMP planner
    chomp_config = {
        "num_waypoints": 15,
        "smoothness_weight": 1.0,
        "obstacle_weight": 2.0,
        "max_iterations": 50
    }
    planners["CHOMP"] = CHOMPPlanner(robot_arm, chomp_config)
    
    # Trajectory optimizer
    traj_config = {
        "num_segments": 8,
        "segment_duration": 0.1,
        "smoothness_weight": 1.0,
        "obstacle_weight": 1.5,
        "velocity_weight": 0.5
    }
    planners["TrajectoryOptimizer"] = TrajectoryOptimizer(robot_arm, traj_config)
    
    logger.info(f"Created {len(planners)} planners")
    return planners


def create_obstacle_scenarios() -> Dict[str, List]:
    """Create different obstacle scenarios.
    
    Returns:
        Dictionary mapping scenario names to obstacle lists.
    """
    scenarios = {}
    
    # Simple scenario
    obstacle_manager = ObstacleManager()
    obstacle_manager.create_scenario_obstacles("simple")
    scenarios["simple"] = obstacle_manager.get_obstacles()
    
    # Cluttered scenario
    obstacle_manager.clear_obstacles()
    obstacle_manager.create_scenario_obstacles("cluttered")
    scenarios["cluttered"] = obstacle_manager.get_obstacles()
    
    # Narrow passage scenario
    obstacle_manager.clear_obstacles()
    obstacle_manager.create_scenario_obstacles("narrow_passage")
    scenarios["narrow_passage"] = obstacle_manager.get_obstacles()
    
    logger.info(f"Created {len(scenarios)} obstacle scenarios")
    return scenarios


def run_single_planning_demo():
    """Run a single planning demonstration."""
    logger.info("Running single planning demonstration")
    
    # Create robot arm
    robot_arm = create_robot_arm()
    
    # Create planners
    planners = create_planners(robot_arm)
    
    # Create obstacles
    obstacle_manager = ObstacleManager()
    obstacles = obstacle_manager.create_scenario_obstacles("simple")
    
    # Define start and goal configurations
    start_config = np.array([0.5, -0.8])
    goal_config = np.array([-0.3, 1.2])
    
    # Create visualization manager
    viz_manager = VisualizationManager()
    
    # Test each planner
    for planner_name, planner in planners.items():
        logger.info(f"Testing {planner_name}")
        
        # Plan path
        start_time = time.time()
        path = planner.plan(start_config, goal_config, obstacles)
        planning_time = time.time() - start_time
        
        if path:
            logger.info(f"{planner_name} found path with {len(path)} waypoints in {planning_time:.3f}s")
            
            # Visualize result
            fig = viz_manager.plot_robot_arm_2d(
                robot_arm, 
                goal_config, 
                obstacles, 
                path,
                title=f"{planner_name} Planning Result"
            )
            plt.show()
            
        else:
            logger.warning(f"{planner_name} failed to find path")


def run_benchmark_demo():
    """Run comprehensive benchmark demonstration."""
    logger.info("Running benchmark demonstration")
    
    # Create robot arm
    robot_arm = create_robot_arm()
    
    # Create planners
    planners = create_planners(robot_arm)
    
    # Create benchmark suite
    benchmark_config = {
        "num_trials": 20,  # Reduced for demo
        "num_obstacles_range": (0, 5)
    }
    benchmark_suite = BenchmarkSuite(robot_arm, benchmark_config)
    
    # Run benchmark
    results = benchmark_suite.run_benchmark(
        list(planners.values()),
        scenarios=["simple", "cluttered"]
    )
    
    # Generate leaderboard
    leaderboard = benchmark_suite.generate_leaderboard()
    
    logger.info("Benchmark Results:")
    logger.info(f"Total planners tested: {leaderboard['summary']['total_planners']}")
    logger.info(f"Total trials: {leaderboard['summary']['total_trials']}")
    logger.info(f"Best success rate: {leaderboard['summary']['best_success_rate']:.3f}")
    logger.info(f"Fastest planner: {leaderboard['summary']['fastest_planner']}")
    
    # Print detailed results
    for planner_data in leaderboard["planners"]:
        logger.info(f"Rank {planner_data['rank']}: {planner_data['name']}")
        logger.info(f"  Success rate: {planner_data['success_rate']:.3f}")
        logger.info(f"  Avg planning time: {planner_data['avg_planning_time']:.3f}s")
        logger.info(f"  Avg path length: {planner_data['avg_path_length']:.3f}")
    
    # Plot comparison
    viz_manager = VisualizationManager()
    fig = viz_manager.plot_metrics_comparison(results)
    plt.show()
    
    return results


def run_animation_demo():
    """Run path execution animation demonstration."""
    logger.info("Running animation demonstration")
    
    # Create robot arm
    robot_arm = create_robot_arm()
    
    # Create RRT planner
    rrt_config = {
        "max_iterations": 300,
        "step_size": 0.1,
        "goal_threshold": 0.1,
        "rewire_radius": 0.3
    }
    planner = RRTPlanner(robot_arm, rrt_config)
    
    # Create obstacles
    obstacle_manager = ObstacleManager()
    obstacles = obstacle_manager.create_scenario_obstacles("simple")
    
    # Define start and goal
    start_config = np.array([0.3, -0.5])
    goal_config = np.array([-0.2, 0.8])
    
    # Plan path
    path = planner.plan(start_config, goal_config, obstacles)
    
    if path:
        logger.info(f"Found path with {len(path)} waypoints")
        
        # Create animation
        viz_manager = VisualizationManager()
        animation = viz_manager.animate_path_execution(robot_arm, path, obstacles)
        
        plt.show()
        
        return animation
    else:
        logger.warning("Failed to find path for animation")
        return None


def run_workspace_analysis_demo():
    """Run workspace analysis demonstration."""
    logger.info("Running workspace analysis demonstration")
    
    # Create robot arm
    robot_arm = create_robot_arm()
    
    # Create obstacles
    obstacle_manager = ObstacleManager()
    obstacles = obstacle_manager.create_scenario_obstacles("cluttered")
    
    # Create visualization manager
    viz_manager = VisualizationManager()
    
    # Plot workspace analysis
    fig = viz_manager.plot_workspace_analysis(robot_arm, obstacles)
    plt.show()
    
    # Test reachability
    test_positions = [
        np.array([4.0, 1.0]),   # Should be reachable
        np.array([0.0, 0.0]),    # Should be reachable
        np.array([-2.0, 3.0]),   # Might be reachable
        np.array([5.0, 5.0])     # Should not be reachable
    ]
    
    logger.info("Testing reachability:")
    for i, pos in enumerate(test_positions):
        solutions = robot_arm.inverse_kinematics(pos)
        reachable = len(solutions) > 0
        logger.info(f"Position {pos}: {'Reachable' if reachable else 'Not reachable'}")


def main():
    """Main demonstration function."""
    logger.info("Starting Manipulation Planning Demonstration")
    
    try:
        # Run demonstrations
        logger.info("=" * 50)
        logger.info("1. Single Planning Demo")
        logger.info("=" * 50)
        run_single_planning_demo()
        
        logger.info("=" * 50)
        logger.info("2. Workspace Analysis Demo")
        logger.info("=" * 50)
        run_workspace_analysis_demo()
        
        logger.info("=" * 50)
        logger.info("3. Animation Demo")
        logger.info("=" * 50)
        run_animation_demo()
        
        logger.info("=" * 50)
        logger.info("4. Benchmark Demo")
        logger.info("=" * 50)
        run_benchmark_demo()
        
        logger.info("=" * 50)
        logger.info("Demonstration completed successfully!")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        raise


if __name__ == "__main__":
    main()
