"""Benchmark script for manipulation planning."""

import numpy as np
import time
import logging
from src.robots.robot_arm import RobotArm2D
from src.planning.rrt_planner import RRTPlanner
from src.planning.chomp_planner import CHOMPPlanner
from src.evaluation.benchmark import BenchmarkSuite

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)


def main():
    """Run benchmark suite."""
    logger.info("Starting Manipulation Planning Benchmark")
    
    # Create robot arm
    robot_arm = RobotArm2D(link_lengths=[3.0, 2.0])
    
    # Create planners
    planners = [
        RRTPlanner(robot_arm, {"max_iterations": 500}),
        CHOMPPlanner(robot_arm, {"num_waypoints": 15})
    ]
    
    # Create benchmark suite
    benchmark_config = {
        "num_trials": 30,
        "num_obstacles_range": (0, 5)
    }
    benchmark_suite = BenchmarkSuite(robot_arm, benchmark_config)
    
    # Run benchmark
    results = benchmark_suite.run_benchmark(
        planners,
        scenarios=["simple", "cluttered"]
    )
    
    # Print results
    leaderboard = benchmark_suite.generate_leaderboard()
    
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    
    print(f"Total planners tested: {leaderboard['summary']['total_planners']}")
    print(f"Total trials: {leaderboard['summary']['total_trials']}")
    print(f"Best success rate: {leaderboard['summary']['best_success_rate']:.3f}")
    print(f"Fastest planner: {leaderboard['summary']['fastest_planner']}")
    
    print("\nDetailed Results:")
    print("-" * 60)
    
    for planner_data in leaderboard["planners"]:
        print(f"\nRank {planner_data['rank']}: {planner_data['name']}")
        print(f"  Success Rate: {planner_data['success_rate']:.3f}")
        print(f"  Avg Planning Time: {planner_data['avg_planning_time']:.3f}s")
        print(f"  Avg Path Length: {planner_data['avg_path_length']:.3f}")
        print(f"  Avg Smoothness: {planner_data['avg_smoothness']:.3f}")
        print(f"  Total Trials: {planner_data['total_trials']}")
    
    # Export results
    benchmark_suite.export_results("benchmark_results.json")
    print(f"\nResults exported to benchmark_results.json")
    
    logger.info("Benchmark completed successfully")


if __name__ == "__main__":
    main()
