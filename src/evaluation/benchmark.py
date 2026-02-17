"""Benchmark suite for manipulation planning algorithms."""

import numpy as np
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
import random
from .metrics import ManipulationMetrics
from ..planning.base_planner import BasePlanner
from ..robots.robot_arm import RobotArm
from ..collision.obstacle_manager import ObstacleManager

logger = logging.getLogger(__name__)


class BenchmarkSuite:
    """Comprehensive benchmark suite for manipulation planning."""
    
    def __init__(self, robot_arm: RobotArm, config: Optional[Dict[str, Any]] = None):
        """Initialize benchmark suite.
        
        Args:
            robot_arm: Robot arm model for testing.
            config: Optional configuration dictionary.
        """
        self.robot_arm = robot_arm
        self.config = config or {}
        
        # Benchmark parameters
        self.num_trials = self.config.get("num_trials", 50)
        self.num_obstacles_range = self.config.get("num_obstacles_range", (0, 10))
        self.workspace_bounds = self.config.get("workspace_bounds", {
            "x_min": -3.0, "x_max": 3.0,
            "y_min": -3.0, "y_max": 3.0
        })
        
        # Results storage
        self.results: Dict[str, ManipulationMetrics] = {}
        
        logger.info(f"Initialized benchmark suite with {self.num_trials} trials")
        
    def run_benchmark(
        self, 
        planners: List[BasePlanner], 
        scenarios: Optional[List[str]] = None
    ) -> Dict[str, ManipulationMetrics]:
        """Run comprehensive benchmark.
        
        Args:
            planners: List of planners to benchmark.
            scenarios: Optional list of scenario names.
            
        Returns:
            Dictionary mapping planner names to metrics.
        """
        if scenarios is None:
            scenarios = ["simple", "cluttered", "narrow_passage"]
            
        logger.info(f"Starting benchmark with {len(planners)} planners and {len(scenarios)} scenarios")
        
        for planner in planners:
            planner_name = planner.name
            logger.info(f"Benchmarking {planner_name}")
            
            metrics = ManipulationMetrics()
            
            for scenario in scenarios:
                logger.info(f"Testing scenario: {scenario}")
                
                # Generate test cases for this scenario
                test_cases = self._generate_test_cases(scenario)
                
                for start_config, goal_config, obstacles in test_cases:
                    # Run planning
                    start_time = time.time()
                    
                    try:
                        path = planner.plan(start_config, goal_config, obstacles)
                        planning_time = time.time() - start_time
                        
                        success = path is not None
                        collision_count = self._count_collisions(path, obstacles) if path else 0
                        
                    except Exception as e:
                        logger.warning(f"Planning failed: {e}")
                        planning_time = time.time() - start_time
                        success = False
                        collision_count = 0
                        path = None
                        
                    # Record metrics
                    metrics.add_result(planning_time, path, success, collision_count)
                    
            self.results[planner_name] = metrics
            
        logger.info("Benchmark completed")
        return self.results
        
    def _generate_test_cases(self, scenario: str) -> List[Tuple[np.ndarray, np.ndarray, List]]:
        """Generate test cases for scenario.
        
        Args:
            scenario: Scenario name.
            
        Returns:
            List of (start_config, goal_config, obstacles) tuples.
        """
        test_cases = []
        
        for _ in range(self.num_trials):
            # Generate random start and goal configurations
            start_config = self._sample_random_config()
            goal_config = self._sample_random_config()
            
            # Generate obstacles based on scenario
            obstacle_manager = ObstacleManager()
            obstacles = obstacle_manager.create_scenario_obstacles(scenario)
            
            test_cases.append((start_config, goal_config, obstacles))
            
        return test_cases
        
    def _sample_random_config(self) -> np.ndarray:
        """Sample random valid configuration."""
        config = np.zeros(self.robot_arm.num_joints)
        
        for i, (min_angle, max_angle) in enumerate(self.robot_arm.joint_limits):
            config[i] = random.uniform(min_angle, max_angle)
            
        return config
        
    def _count_collisions(self, path: List[np.ndarray], obstacles: List) -> int:
        """Count collisions in path."""
        if not path:
            return 0
            
        collision_count = 0
        
        for config in path:
            if not self.robot_arm.is_valid_configuration(config):
                collision_count += 1
                continue
                
            # Check obstacle collisions
            end_effector_pos = self.robot_arm.forward_kinematics(config)
            
            for obstacle in obstacles:
                distance = np.linalg.norm(end_effector_pos - obstacle.position)
                if distance < obstacle.radius:
                    collision_count += 1
                    break
                    
        return collision_count
        
    def generate_leaderboard(self) -> Dict[str, Any]:
        """Generate leaderboard from benchmark results.
        
        Returns:
            Dictionary with leaderboard data.
        """
        if not self.results:
            return {"error": "No benchmark results available"}
            
        leaderboard = {
            "planners": [],
            "summary": {}
        }
        
        # Sort planners by success rate
        sorted_planners = sorted(
            self.results.items(),
            key=lambda x: x[1].get_summary().get("success_rate", 0),
            reverse=True
        )
        
        for rank, (planner_name, metrics) in enumerate(sorted_planners, 1):
            summary = metrics.get_summary()
            
            planner_data = {
                "rank": rank,
                "name": planner_name,
                "success_rate": summary.get("success_rate", 0),
                "avg_planning_time": summary.get("avg_planning_time", 0),
                "avg_path_length": summary.get("avg_path_length", 0),
                "avg_smoothness": summary.get("avg_smoothness", 0),
                "avg_control_effort": summary.get("avg_control_effort", 0),
                "total_trials": summary.get("total_trials", 0)
            }
            
            leaderboard["planners"].append(planner_data)
            
        # Overall summary
        leaderboard["summary"] = {
            "total_planners": len(self.results),
            "total_trials": sum(m.get_summary().get("total_trials", 0) for m in self.results.values()),
            "best_success_rate": max(m.get_summary().get("success_rate", 0) for m in self.results.values()),
            "fastest_planner": min(
                self.results.items(),
                key=lambda x: x[1].get_summary().get("avg_planning_time", float('inf'))
            )[0]
        }
        
        return leaderboard
        
    def run_ablation_study(
        self, 
        planner: BasePlanner, 
        parameter_name: str, 
        parameter_values: List[Any]
    ) -> Dict[str, ManipulationMetrics]:
        """Run ablation study for a planner parameter.
        
        Args:
            planner: Planner to test.
            parameter_name: Name of parameter to vary.
            parameter_values: List of parameter values to test.
            
        Returns:
            Dictionary mapping parameter values to metrics.
        """
        logger.info(f"Running ablation study for {parameter_name}")
        
        ablation_results = {}
        
        for value in parameter_values:
            # Create planner with modified parameter
            config = planner.config.copy()
            config[parameter_name] = value
            
            # Create new planner instance
            modified_planner = planner.__class__(planner.robot_arm, config)
            
            # Run benchmark
            results = self.run_benchmark([modified_planner])
            ablation_results[str(value)] = results[modified_planner.name]
            
        return ablation_results
        
    def export_results(self, filename: str):
        """Export benchmark results to file.
        
        Args:
            filename: Output filename.
        """
        import json
        
        export_data = {}
        
        for planner_name, metrics in self.results.items():
            export_data[planner_name] = {
                "summary": metrics.get_summary(),
                "detailed_stats": metrics.get_detailed_stats()
            }
            
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
            
        logger.info(f"Results exported to {filename}")
        
    def plot_comparison(self, metrics_to_plot: List[str] = None):
        """Plot comparison of planner performance.
        
        Args:
            metrics_to_plot: List of metrics to plot.
        """
        if metrics_to_plot is None:
            metrics_to_plot = ["success_rate", "avg_planning_time", "avg_path_length"]
            
        import matplotlib.pyplot as plt
        
        planner_names = list(self.results.keys())
        
        fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(5*len(metrics_to_plot), 5))
        if len(metrics_to_plot) == 1:
            axes = [axes]
            
        for i, metric in enumerate(metrics_to_plot):
            values = []
            for planner_name in planner_names:
                summary = self.results[planner_name].get_summary()
                values.append(summary.get(metric, 0))
                
            axes[i].bar(planner_names, values)
            axes[i].set_title(metric.replace('_', ' ').title())
            axes[i].set_ylabel(metric.replace('_', ' ').title())
            axes[i].tick_params(axis='x', rotation=45)
            
        plt.tight_layout()
        plt.show()
